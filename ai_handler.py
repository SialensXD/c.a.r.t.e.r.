"""AI handler — Картер через нативный Gemini SDK с веб-поиском и диагностикой grounding."""

import re
import logging
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Optional
from google import genai
from google.genai import types

from config import GEMINI_API_KEY, GEMINI_MODEL, OWNER_NAME, TZ_OFFSET_HOURS

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Команда для принудительного веб-поиска: «Картер, найди ...»
SEARCH_COMMAND_RE = re.compile(r"^\s*картер\s*[,.]?\s*найди\b", re.IGNORECASE)


def is_search_command(text: str) -> bool:
    """True, если сообщение начинается с 'Картер, найди ...'."""
    return bool(SEARCH_COMMAND_RE.match(text or ""))


# ============================================================
# мой промпт 
# ============================================================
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
- Естественно и тепло. Без канцелярита и сухости, но и без лишнего сленга, мата или спама эмодзи.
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
# Промпт для других людей (анворкед)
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

    def _build_system_prompt(
        self,
        is_owner: bool,
        user_name: str = "незнакомец",
        message_count: int = 1,
        enable_search: bool = False,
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
            prompt += (
                "\n\n# Особое указание\n"
                "Сэр дал команду «Картер, найди». Обязательно используй "
                "веб-поиск, чтобы дать актуальный ответ. Не отвечай по памяти."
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

    @staticmethod
    def _did_grounding_happen(response) -> bool:
        """True, если модель реально выполнила веб-поиск (grounding)."""
        try:
            for c in (getattr(response, "candidates", None) or []):
                gm = getattr(c, "grounding_metadata", None)
                if gm is None:
                    continue
                if (getattr(gm, "web_search_queries", None)
                        or getattr(gm, "grounding_chunks", None)
                        or getattr(gm, "search_entry_point", None)):
                    return True
        except Exception as e:
            logger.debug(f"[GEMINI] grounding check failed: {e}")
        return False

    @staticmethod
    def _extract_search_queries(response) -> list:
        """Достаём поисковые запросы из метаданных (для логов)."""
        queries = []
        try:
            for c in (getattr(response, "candidates", None) or []):
                gm = getattr(c, "grounding_metadata", None)
                if gm is None:
                    continue
                q = getattr(gm, "web_search_queries", None)
                if q:
                    queries.extend(q)
        except Exception:
            pass
        return queries

    async def generate_response(
        self,
        user_message: str,
        conversation_history: Optional[List[Dict]] = None,
        message_count: int = 1,
        is_owner: bool = True,
        user_name: str = "незнакомец",
        enable_search: bool = False,
    ) -> str:
        system_prompt = self._build_system_prompt(
            is_owner=is_owner,
            user_name=user_name,
            message_count=message_count,
            enable_search=enable_search,
        )

        history = list(conversation_history or [])[-10:]
        contents = self._history_to_contents(history)

        # Не дублируем user-сообщение, если оно уже в истории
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

        config_kwargs = dict(
            system_instruction=system_prompt,
            temperature=0.75,
            max_output_tokens=2500,
        )
        if enable_search:
            config_kwargs["tools"] = [
                types.Tool(google_search=types.GoogleSearch())
            ]
        config = types.GenerateContentConfig(**config_kwargs)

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

        # --- Диагностика grounding ---
        did_search = self._did_grounding_happen(response)
        search_queries = self._extract_search_queries(response)

        logger.info(
            f"[GEMINI] OK is_owner={is_owner} contents={len(contents)} "
            f"model={self.model} search_requested={enable_search} "
            f"did_search={did_search} queries={search_queries}"
        )
        if enable_search and not did_search:
            logger.warning(
                "[GEMINI] Search requested but NOT performed "
                "(likely free tier or unsupported model). "
                "Model responded from memory."
            )

        return response.text or "Секунду, Сэр. Что-то не отвечает."

    async def close(self):
        # у google-genai клиент не требует явного закрытия, но оставим на будущее
        pass


ai_handler = AIHandler()
