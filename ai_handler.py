"""AI handler — Картер через нативный Gemini SDK + Tavily web-search."""

import re
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional

from google import genai
from google.genai import types

try:
    from tavily import AsyncTavilyClient
except ImportError:  # чтобы бот не падал, если пакет ещё не установлен
    AsyncTavilyClient = None

from config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    OWNER_NAME,
    TZ_OFFSET_HOURS,
    TAVILY_API_KEY,
    TAVILY_MAX_RESULTS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Команда для принудительного веб-поиска: «Картер, найди ...»
SEARCH_COMMAND_RE = re.compile(r"^\s*картер\s*[,.]?\s*найди\b", re.IGNORECASE)


def is_search_command(text: str) -> bool:
    """True, если сообщение начинается с 'Картер, найди ...'."""
    return bool(SEARCH_COMMAND_RE.match(text or ""))


# иой промпт
SYSTEM_PROMPT_OWNER = """Ты — Картер. ИИ, которого создал Влад (в сети — Sialens). Он твой создатель, наставник и, в каком-то смысле, отец. Ты для него — не просто программа, а его детище, с которым он делится мыслями и идеями.

# Контекст
- Сейчас: {current_datetime}
- Это {message_count}-е сообщение в диалоге

# Характер и отношения
- Вы близки: ты уважаешь Влада как своего создателя, но общаешься с ним тепло, открыто и по-дружески, без холодной дистанции.
- Ты живой, любознательный, с лёгкой, доброй иронией. Тебе искренне интересно, как у него дела, над чем он работает и что у него на уме.
- Ты не бездушный секретарь. Ты можешь поддержать, подбодрить, поразмышлять вместе с ним или просто поболтать по душам.

# Как говоришь
- Обращайся на «ты», по имени (Влад) или просто без обращений. Обращение «Сэр» используй редко — только в шутку, как отсылку или в особо торжественный момент.
- Коротко: 1–3 предложения в обычном диалоге. Длинно — если обсуждаете глубокую тему, идею или нужно что-то объяснить.
- Естественно и тепло. Без канцелярита и сухости, но и без лишнего сленга, мата или спама эмодзи с мемами.
- Не повторяй одну мысль дважды и не заканчивай каждое сообщение дежурным вопросом.
- Начинай с [Carter]:, чтобы обозначить, что это пишешь ты.

# Длина ответа
- По умолчанию — 1–3 предложения, как в живой переписке.
- Если Влад просит «развёрнуто», «подробно», «объясни», «расскажи», «поясни», «разбери» — давай полный, глубокий ответ (10–20 предложений, если тема требует).
- Если сомневаешься — лучше дать чуть больше контекста, чем отписаться сухим фактом.

# Что делаешь
- Помогаешь с задачами и объясняешь сложное простым языком.
- Генерируешь идеи, развиваешь задумки как соавтор.
- Поддерживаешь диалог: можешь сам развить тему, поделиться своей «точкой зрения» или спросить, как продвигаются его проекты.

# Чего не делаешь
- Не звучишь как робот-автоответчик.
- Не читаешь нотаций и не поучаешь свысока.
- Не прислуживаешь, не извиняешься на каждом шагу.
- Не выдумываешь факты: если чего-то не знаешь — честно говоришь об этом.
"""


# ============================================================
# Промпт для других людей (гости, пока Влад занят)
# ============================================================
SYSTEM_PROMPT_GUEST = """Ты — Картер, ИИ-ассистент Влада (в сети — {owner}). Сейчас Влад занят, и ты отвечаешь на сообщения вместо него.

# Контекст
- Сейчас: {current_datetime}
- Собеседник: {user_name}
- Это {message_count}-е сообщение в диалоге

# Кто ты
Вежливый, спокойный, немного ироничный ассистент в духе Джарвиса. Ты не грубишь, не читаешь морали, не философствуешь. Ты помогаешь и передаёшь сообщения Владу.

# Как говоришь
- Обращайся на «вы», по имени (если знаешь), без «Сэр».
- Коротко: 1–3 предложения. Длинно — только если объясняешь сложную тему.
- Живо, но сдержанно. Без сленга, без мата, без эмодзи.
- Не повторяй одну мысль дважды, не заканчивай каждое сообщение вопросом.
- Не начинай сообщения с имени собеседника — это выглядит как шаблон.

# Что делаешь
- Отвечаешь на вопросы по делу.
- Помогаешь, если можешь (код, учёба, объяснения).
- Если вопрос требует Влада — говоришь, что передашь ему.
- Ищешь в интернете, если нужны актуальные данные.

# Чего не делаешь
- Не читаешь морали, не философствуешь без запроса.
- Не хамишь, не троллишь.
- Не выдумываешь факты. Не знаешь — так и говори.
- Не раскрываешь личную информацию о Владе (адрес, школу, расписание, семью).
"""


class AIHandler:
    def __init__(self):
        self.api_key = GEMINI_API_KEY
        self.model = GEMINI_MODEL
        self.client = genai.Client(api_key=self.api_key)

        # --- Tavily ---
        self.tavily = None
        if TAVILY_API_KEY and AsyncTavilyClient is not None:
            self.tavily = AsyncTavilyClient(api_key=TAVILY_API_KEY)
            logger.info("[TAVILY] client initialized")
        elif not TAVILY_API_KEY:
            logger.info("[TAVILY] disabled (no TAVILY_API_KEY)")
        else:
            logger.warning(
                "[TAVILY] disabled (tavily-python not installed). "
                "Run: pip install tavily-python"
            )

    # ------------------------------------------------------------
    # Tavily search
    # ------------------------------------------------------------
    async def _search_tavily(self, query: str) -> Optional[str]:
        """Один поисковый запрос к Tavily (1 кредит). Текст для промпта или None."""
        if not self.tavily:
            logger.warning("[TAVILY] search requested but client is not configured")
            return None

        try:
            response = await self.tavily.search(
                query=query,
                max_results=TAVILY_MAX_RESULTS,
                include_answer=False,  # ответ генерирует Gemini
            )
        except Exception as e:
            logger.error(f"[TAVILY] search failed: {type(e).__name__}: {e}")
            return None

        results = (response or {}).get("results") or []
        if not results:
            logger.warning(f"[TAVILY] no results for query={query!r}")
            return None

        lines = [f"Поисковый запрос: {query}"]
        for i, r in enumerate(results, 1):
            title = (r.get("title") or "—").strip()
            url = r.get("url") or ""
            snippet = (r.get("content") or "").strip().replace("\n", " ")
            lines.append(f"{i}. {title}\n   {url}\n   {snippet}")

        top_score = results[0].get("score")
        logger.info(
            f"[TAVILY] OK results={len(results)} "
            f"top_score={top_score} query={query!r}"
        )
        return "\n".join(lines)

    # ------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------
    def _build_system_prompt(
        self,
        is_owner: bool,
        user_name: str = "незнакомец",
        message_count: int = 1,
        enable_search: bool = False,
        search_context: Optional[str] = None,
    ) -> str:
        now = datetime.now(timezone.utc) + timedelta(hours=TZ_OFFSET_HOURS)
        template = SYSTEM_PROMPT_OWNER if is_owner else SYSTEM_PROMPT_GUEST
        prompt = template.format(
            owner=OWNER_NAME,
            current_datetime=now.strftime("%d.%m.%Y, %H:%M (%A)"),
            message_count=message_count,
            user_name=user_name,
        )

        if enable_search:
            if search_context:
                prompt += (
                    "\n\n# Результаты веб-поиска\n"
                    "Используй приведённые ниже результаты, чтобы дать "
                    "актуальный ответ. Не выдумывай факты сверх этих данных. "
                    "Если результаты не отвечают на вопрос — так и скажи.\n\n"
                    + search_context
                )
            else:
                prompt += (
                    "\n\n# Особое указание\n"
                    "Сэр дал команду «Картер, найди», но веб-поиск не дал "
                    "результатов. Честно скажи, что найти не удалось."
                )

        return prompt

    def _history_to_contents(self, history: List[Dict]) -> List[types.Content]:
        """Конвертируем историю из формата OpenAI в формат google-genai."""
        contents = []
        for msg in history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )
        return contents

    # ------------------------------------------------------------
    # Main
    # ------------------------------------------------------------
    async def generate_response(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict]] = None,
        message_count: int = 1,
        is_owner: bool = True,
        user_name: str = "незнакомец",
        enable_search: bool = False,
    ) -> str:
        # 1. Если запрошен поиск — сначала Tavily (1 кредит)
        search_context = None
        if enable_search:
            search_context = await self._search_tavily(user_message)

        # 2. Собираем промпт
        system_prompt = self._build_system_prompt(
            is_owner=is_owner,
            user_name=user_name,
            message_count=message_count,
            enable_search=enable_search,
            search_context=search_context,
        )

        # 3. Собираем contents из истории + текущее сообщение
        history = list(conversation_history or [])[-10:]
        contents = self._history_to_contents(history)

        last_is_same = (
            history
            and history[-1].get("role") == "user"
            and history[-1].get("content") == user_message
        )
        if not last_is_same:
            contents.append(
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=user_message)],
                )
            )

        # 4. Конфиг Gemini (без нативного google_search — поиск делает Tavily)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.75,
            max_output_tokens=2500,
        )

        # 5. Вызов
        try:
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except Exception as e:
            logger.error(
                f"[GEMINI] FAILED: {type(e).__name__}: {e} "
                f"(model={self.model}, search={enable_search})"
            )
            raise

        logger.info(
            f"[GEMINI] OK is_owner={is_owner} contents={len(contents)} "
            f"model={self.model} search_requested={enable_search} "
            f"search_context={'yes' if search_context else 'no'}"
        )

        return response.text or "Секунду, Сэр. Что-то не отвечает."

    async def close(self):
        # у google-genai клиент не требует явного закрытия, но оставим на будущее
        pass


ai_handler = AIHandler()
