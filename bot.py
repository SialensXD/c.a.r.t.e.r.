print("=== СТАРТ AI-АССИСТЕНТА ===", flush=True)
import os
import sys
import logging
import asyncio
from datetime import datetime, timezone, timedelta
from pathlib import Path
from collections import OrderedDict

from config import (
    OWNER_USER_ID,
    BOT_TOKEN,
    DATABASE_URL,
    PORT,
    WEBHOOK_SECRET,
    WEBHOOK_PATH,
    TZ_OFFSET_HOURS,
    webhook_url,
)
from ai_handler import ai_handler, is_search_command
from handlers.user import register_user_handlers

from aiohttp import web
from aiogram import Bot, Dispatcher, types, F
from aiogram.filters import Command
from aiogram.utils.keyboard import InlineKeyboardBuilder
from aiogram.webhook.aiohttp_server import SimpleRequestHandler, setup_application
from aiogram.types import BotCommand

logging.basicConfig(level=logging.INFO, stream=sys.stdout)
logger = logging.getLogger(__name__)

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()
db_pool = None

START_TIME = datetime.now(timezone.utc)
APP_ROOT = Path(__file__).resolve().parent

# Глобальное состояние Картера: включён / полностью отключён
carter_enabled = True
carter_since = None

# Ограниченный буфер в памяти (LRU на 500 юзеров, по 20 сообщений)
MAX_MEMORY_USERS = 500
conversation_history: "OrderedDict[int, list]" = OrderedDict()

# Локи на чат — чтобы не было гонок при быстрых сериях сообщений
_chat_locks: dict[int, asyncio.Lock] = {}


def _get_lock(chat_id: int) -> asyncio.Lock:
    lock = _chat_locks.get(chat_id)
    if lock is None:
        lock = asyncio.Lock()
        _chat_locks[chat_id] = lock
    return lock


def _remember_history(user_id: int, history: list):
    """Кладём историю в память с ограничением по количеству юзеров."""
    conversation_history[user_id] = history
    conversation_history.move_to_end(user_id)
    while len(conversation_history) > MAX_MEMORY_USERS:
        conversation_history.popitem(last=False)


def _fmt_local(dt) -> str:
    if not dt:
        return "—"
    return (dt + timedelta(hours=TZ_OFFSET_HOURS)).strftime("%H:%M")


async def health_check(request):
    """Эндпоинт проверки здоровья бота для Render."""
    return web.Response(text="OK", status=200)


async def init_db():
    global db_pool
    if not DATABASE_URL:
        logging.info("⚠️ База данных не настроена. Работаем без БД.")
        return

    try:
        import asyncpg
        dsn = DATABASE_URL.replace("postgres://", "postgresql://")
        db_pool = await asyncpg.create_pool(
            dsn=dsn,
            statement_cache_size=0,
            min_size=1,
            max_size=5,
        )
        async with db_pool.acquire() as conn:
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id BIGINT PRIMARY KEY,
                    username TEXT,
                    first_name TEXT,
                    last_ai_response TIMESTAMPTZ,
                    message_count INTEGER NOT NULL DEFAULT 0
                );
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id BIGSERIAL PRIMARY KEY,
                    user_id BIGINT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
                );
            """)
            await conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conversation_history_user_id 
                ON conversation_history(user_id, created_at DESC);
            """)
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
        logging.info("✅ Подключение к БД успешно!")
    except Exception as e:
        logging.warning(f"⚠️ Не удалось подключиться к БД: {e}")


async def load_carter_state():
    """Подгружаем состояние Картера из БД после рестарта."""
    global carter_enabled, carter_since
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT value, updated_at FROM settings WHERE key = 'carter_enabled'"
            )
            if row:
                carter_enabled = row["value"] == "1"
                carter_since = row["updated_at"]
                logging.info(
                    f"⚙️ carter_enabled={carter_enabled} (с {carter_since})"
                )
    except Exception as e:
        logging.error(f"Ошибка загрузки carter_enabled: {e}")


async def save_carter_state():
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES ('carter_enabled', $1, NOW())
                ON CONFLICT (key) DO UPDATE
                SET value = EXCLUDED.value, updated_at = NOW()
                """,
                "1" if carter_enabled else "0",
            )
    except Exception as e:
        logging.error(f"Ошибка сохранения carter_enabled: {e}")


async def save_user_message(user_id: int, username: str, first_name: str):
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO users (user_id, username, first_name, message_count)
                VALUES ($1, $2, $3, 1)
                ON CONFLICT (user_id) DO UPDATE 
                SET username = EXCLUDED.username,
                    first_name = EXCLUDED.first_name,
                    message_count = users.message_count + 1
                """,
                user_id, username, first_name
            )
    except Exception as e:
        logging.error(f"Ошибка сохранения пользователя: {e}")


async def save_conversation_message(user_id: int, role: str, content: str):
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO conversation_history (user_id, role, content)
                VALUES ($1, $2, $3)
                """,
                user_id, role, content
            )
    except Exception as e:
        logging.error(f"Ошибка сохранения сообщения в историю: {e}")


async def load_conversation_history(user_id: int, limit: int = 20) -> list:
    if not db_pool:
        return []
    try:
        async with db_pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT role, content 
                FROM conversation_history 
                WHERE user_id = $1 
                ORDER BY created_at DESC 
                LIMIT $2
                """,
                user_id, limit
            )
            return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
    except Exception as e:
        logging.error(f"Ошибка загрузки истории: {e}")
        return []


async def clear_conversation_history(user_id: int):
    if not db_pool:
        return
    try:
        async with db_pool.acquire() as conn:
            await conn.execute("DELETE FROM conversation_history WHERE user_id = $1", user_id)
    except Exception as e:
        logging.error(f"Ошибка очистки истории: {e}")


def get_carter_keyboard():
    builder = InlineKeyboardBuilder()
    if carter_enabled:
        builder.button(text="🔴 Отключить Картера", callback_data="toggle_carter")
    else:
        builder.button(text="🟢 Включить Картера", callback_data="toggle_carter")
    builder.adjust(1)
    return builder.as_markup()


def _carter_status_text() -> str:
    state = "🟢 ВКЛЮЧЁН" if carter_enabled else "🔴 ОТКЛЮЧЁН"
    hint = (
        "Картер отвечает только на твои сообщения."
        if carter_enabled
        else "Картер полностью отключён и никому не отвечает."
    )
    return (
        f"👀 <b>Привет, я из будущего, снова фиксы?</b>\n\n"
        f"Картер: {state}\n"
        f"Последнее изменение: {_fmt_local(carter_since)}\n\n"
        f"{hint}"
    )


@dp.callback_query(F.data == "toggle_carter")
async def toggle_carter_mode(callback: types.CallbackQuery):
    global carter_enabled, carter_since
    if callback.from_user.id != OWNER_USER_ID:
        await callback.answer("⚠️ Эта команда только для владельца!", show_alert=True)
        return

    carter_enabled = not carter_enabled
    carter_since = datetime.now(timezone.utc)
    await save_carter_state()

    status = "включён" if carter_enabled else "отключён"
    await callback.answer(f"✅ Картер {status}!")

    await callback.message.edit_text(
        _carter_status_text(),
        reply_markup=get_carter_keyboard(),
        parse_mode="HTML"
    )


@dp.message(Command("status"))
async def cmd_status(message: types.Message):
    uptime = datetime.now(timezone.utc) - START_TIME
    uptime -= timedelta(microseconds=uptime.microseconds)

    text = (
        "🤖 <b>СТАТУС AI-АССИСТЕНТА</b>\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"🟢 Состояние: <b>Онлайн</b>\n\n"
        f"⏱  Аптайм: <b>{uptime}</b>\n\n"
        f"🤖 Картер: <b>{'🟢 ВКЛЮЧЁН' if carter_enabled else '🔴 ОТКЛЮЧЁН'}</b>\n\n"
        f"💬 Диалогов в памяти: <b>{len(conversation_history)}</b>\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━"
    )

    if message.from_user.id == OWNER_USER_ID:
        text += "\n\n" + (
            "🟢 Картер отвечает на твои сообщения"
            if carter_enabled
            else "🔴 Картер полностью отключён"
        )
        await message.answer(text, reply_markup=get_carter_keyboard(), parse_mode="HTML")
    else:
        await message.answer(text, parse_mode="HTML")


@dp.message(Command("carter_on"))
async def cmd_carter_on(message: types.Message):
    if message.from_user.id != OWNER_USER_ID:
        await message.answer("⚠️ Эта команда только для владельца!")
        return
    global carter_enabled, carter_since
    carter_enabled = True
    carter_since = datetime.now(timezone.utc)
    await save_carter_state()
    await message.answer(
        "🟢 <b>КАРТЕР ВКЛЮЧЁН</b>\n\nТеперь он отвечает на твои сообщения.",
        reply_markup=get_carter_keyboard(),
        parse_mode="HTML"
    )


@dp.message(Command("carter_off"))
async def cmd_carter_off(message: types.Message):
    if message.from_user.id != OWNER_USER_ID:
        await message.answer("⚠️ Эта команда только для владельца!")
        return
    global carter_enabled, carter_since
    carter_enabled = False
    carter_since = datetime.now(timezone.utc)
    await save_carter_state()
    await message.answer(
        "🔴 <b>КАРТЕР ОТКЛЮЧЁН</b>\n\nОн больше не отвечает.",
        reply_markup=get_carter_keyboard(),
        parse_mode="HTML"
    )


@dp.message(Command("reset"))
async def cmd_reset(message: types.Message):
    if message.from_user.id != OWNER_USER_ID:
        await message.answer("⚠️ Эта команда только для владельца!")
        return
    conversation_history.clear()
    if db_pool:
        try:
            async with db_pool.acquire() as conn:
                await conn.execute("DELETE FROM conversation_history")
        except Exception as e:
            logging.error(f"Ошибка очистки истории в БД: {e}")
    await message.answer("🗑 <b>История диалогов сброшена!</b>", parse_mode="HTML")


@dp.message(Command("resetuser"))
async def cmd_reset_user(message: types.Message):
    if message.from_user.id != OWNER_USER_ID:
        await message.answer("⚠️ Эта команда только для владельца!")
        return
    try:
        args = message.text.split()
        if len(args) < 2:
            await message.answer("Использование: /resetuser user_id")
            return
        target_user_id = int(args[1])
        conversation_history.pop(target_user_id, None)
        if db_pool:
            await clear_conversation_history(target_user_id)
        await message.answer(f"🗑 История диалога для пользователя {target_user_id} сброшена!")
    except ValueError:
        await message.answer("⚠️ Неверный формат user_id. Используйте число.")


@dp.business_message()
async def handle_message(message: types.Message):
    user_id = message.from_user.id
    username = message.from_user.username or ""
    first_name = message.from_user.first_name
    is_owner = (user_id == OWNER_USER_ID)

    logging.info(
        f"[BIZ] user={user_id} bcid={message.business_connection_id} "
        f"chat={message.chat.id} is_owner={is_owner} text={message.text!r}"
    )

    # Команды не трогаем
    if message.text and message.text.startswith("/"):
        return

    if not message.text:
        logging.info("[BIZ] skip: no text")
        return

    # Отвечаем ТОЛЬКО хозяину и ТОЛЬКО когда Картер включён.
    if not is_owner:
        logging.info("[BIZ] skip: not owner")
        return
    if not carter_enabled:
        logging.info("[BIZ] skip: carter disabled")
        return

    bcid = message.business_connection_id

    try:
        await bot.send_chat_action(
            chat_id=message.chat.id,
            action="typing",
            business_connection_id=bcid,
        )
    except Exception as e:
        logging.warning(f"[BIZ] send_chat_action failed: {e}")

    # Сериализуем обработку одного чата: история → генерация → отправка → сохранение
    async with _get_lock(message.chat.id):
        history_key = message.chat.id
        history = list(conversation_history.get(history_key, []))[-10:]
        message_count = len(history) // 2 + 1

        enable_search = is_search_command(message.text)
        logging.info(f"[BIZ] enable_search={enable_search}")

        # --- GEMINI с ретраем ---
        ai_response = None
        for attempt in range(2):
            try:
                logging.info(
                    f"[BIZ] calling Gemini, attempt={attempt + 1}, "
                    f"is_owner={is_owner}, history_len={len(history)}, "
                    f"msg_count={message_count}, search={enable_search}"
                )
                ai_response = await ai_handler.generate_response(
                    message.text,
                    history,
                    message_count=message_count,
                    is_owner=is_owner,
                    user_name=first_name or "незнакомец",
                    enable_search=enable_search,
                )
                if ai_response and ai_response.strip():
                    logging.info(f"[BIZ] Gemini OK, len={len(ai_response)}")
                    break
            except Exception as e:
                logging.error(
                    f"[BIZ] Gemini FAILED attempt {attempt + 1}: "
                    f"{type(e).__name__}: {e}",
                    exc_info=True,
                )
                if attempt == 0:
                    await asyncio.sleep(2)

        if not ai_response or not ai_response.strip():
            ai_response = "Секунду, отец... Что-то не так 😧"

        # Дедупликация предложений внутри одного ответа
        import re as _re

        def _words(s: str) -> set:
            return {w for w in _re.findall(r"\w+", s.lower()) if len(w) > 3}

        sentences = [s.strip() for s in _re.split(r"[.!?]+", ai_response) if s.strip()]
        seen_keys = set()
        seen_word_sets = []
        unique = []
        for s in sentences:
            key = s.lower()
            if key in seen_keys:
                continue
            w = _words(s)
            is_dup = False
            for prev in seen_word_sets:
                if not w or not prev:
                    continue
                if len(w & prev) / max(len(w), 1) >= 0.7:
                    is_dup = True
                    break
            if is_dup:
                continue
            seen_keys.add(key)
            seen_word_sets.append(w)
            unique.append(s)

        if len(unique) < len(sentences):
            ai_response = ". ".join(unique)
            if not ai_response.endswith((".", "!", "?")):
                ai_response += "."
            logging.info(f"[BIZ] dedup: {len(sentences)} -> {len(unique)}")

        if len(ai_response) > 4000:
            ai_response = ai_response[:4000] + "..."

        # --- Отправка ---
        sent = False

        if bcid:
            try:
                await bot.send_message(
                    chat_id=message.chat.id,
                    text=ai_response,
                    business_connection_id=bcid,
                )
                sent = True
                logging.info("[BIZ] sent via send_message + bcid")
            except Exception as e:
                logging.error(f"[BIZ] send+bcid FAILED: {e}", exc_info=True)

        if not sent and bcid:
            try:
                await message.answer(ai_response, business_connection_id=bcid)
                sent = True
            except Exception as e:
                logging.error(f"[BIZ] answer+bcid FAILED: {e}", exc_info=True)

        if not sent:
            try:
                await message.answer(ai_response)
                sent = True
            except Exception as e:
                logging.error(f"[BIZ] answer FAILED: {e}", exc_info=True)

        if sent:
            new_history = (
                history
                + [
                    {"role": "user", "content": message.text},
                    {"role": "assistant", "content": ai_response},
                ]
            )[-10:]
            _remember_history(history_key, new_history)


async def on_startup(dispatcher: Dispatcher):
    await init_db()
    await load_carter_state()
    register_user_handlers(dispatcher)
    await bot.set_my_commands([
        BotCommand(command="start", description="Начать"),
        BotCommand(command="help", description="Помощь"),
        BotCommand(command="status", description="Статус бота"),
        BotCommand(command="carter_on", description="Включить Картера"),
        BotCommand(command="carter_off", description="Отключить Картера"),
        BotCommand(command="reset", description="Сбросить историю всех диалогов"),
        BotCommand(command="resetuser", description="Сбросить историю для пользователя"),
    ])
    logging.info("✅ Бот инициализирован!")


async def on_shutdown(dispatcher: Dispatcher):
    await ai_handler.close()
    if db_pool:
        await db_pool.close()
    logging.info("👋 Бот остановлен")


async def main():
    webhook = webhook_url()

    if webhook:
        app = web.Application()
        app.router.add_get("/health", health_check)

        SimpleRequestHandler(
            dispatcher=dp,
            bot=bot,
            secret_token=WEBHOOK_SECRET,
        ).register(app, path=WEBHOOK_PATH)

        setup_application(app, dp, bot=bot)
        dp.startup.register(on_startup)
        dp.shutdown.register(on_shutdown)

        await bot.set_webhook(
            url=webhook,
            secret_token=WEBHOOK_SECRET,
            drop_pending_updates=True
        )

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host="0.0.0.0", port=PORT)
        await site.start()

        logging.info(f"🚀 Webhook запущен на порту {PORT}")
        await asyncio.Event().wait()
    else:
        dp.startup.register(on_startup)
        dp.shutdown.register(on_shutdown)
        await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("👋 Бот остановлен пользователем")
    except Exception as e:
        logging.error(f"❌ Критическая ошибка: {e}")
        raise
