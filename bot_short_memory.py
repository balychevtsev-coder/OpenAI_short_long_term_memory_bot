import asyncio
import os
import logging
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, TypedDict

from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message
from aiogram.filters import CommandStart
from aiogram.enums.parse_mode import ParseMode
from aiogram.client.default import DefaultBotProperties

# OpenAI официальная SDK (Chat Completions)
from openai import OpenAI


# -----------------------------
# Константы и настройки
# -----------------------------
MAX_HISTORY_MESSAGES = 10  # хранить последние N сообщений (и пользователя, и бота)


class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


# Память в оперативке: user_id -> кольцевая очередь последних сообщений
memory: Dict[int, Deque[ChatMessage]] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_MESSAGES))

# Глобальные клиенты/модель инициализируются при старте.
openai_client: Optional[OpenAI] = None
openai_model: str = "gpt-4o-mini"


def load_env_from_file(path: str = ".env") -> None:
    """Простая загрузка переменных из файла .env формата KEY=VALUE."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


# Маршрутизатор aiogram 3.x
router = Router()


def require_env(var_name: str) -> str:
    """Вернуть значение переменной окружения или бросить понятную ошибку.

    Ожидается, что значения заданы в файле .env (или в окружении системы).
    """
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Требуется переменная окружения {var_name} (проверьте файл .env)")
    return value


def build_messages_for_openai(user_id: int, user_text: str) -> List[ChatMessage]:
    """Формируем массив сообщений для Chat Completions.

    Включаем короткую память (историю) и текущее сообщение пользователя.
    Можно добавить системную роль для стиля ответов.
    """
    history = list(memory[user_id])  # уже обрезанная до MAX_HISTORY_MESSAGES

    system_prompt: ChatMessage = {
        "role": "system",
        "content": (
            "Ты — дружелюбный и лаконичный помощник. Отвечай по делу."
        ),
    }

    return [system_prompt, *history, {"role": "user", "content": user_text}]


async def generate_reply(client: OpenAI, model: str, messages: List[ChatMessage]) -> str:
    """Запрашиваем ответ у OpenAI Chat Completions."""
    completion = await asyncio.to_thread(
        client.chat.completions.create,
        model=model,
        messages=messages,
    )
    return completion.choices[0].message.content or ""


@router.message(CommandStart())
async def on_start(message: Message) -> None:
    """Обработчик /start."""
    await message.answer(
        "Привет! Я бот с короткой памятью. Напиши мне сообщение — я запомню контекст последних 10 реплик."
    )


@router.message(F.text)
async def on_text(message: Message, bot: Bot) -> None:
    """Основной обработчик текстовых сообщений."""
    if openai_client is None:
        await message.answer("OpenAI клиент не инициализирован. Проверьте значение OPENAI_API_KEY в файле .env.")
        return

    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text or ""

    # Обновляем память: добавляем сообщение пользователя
    memory[user_id].append({"role": "user", "content": user_text})

    # Строим вход для Chat Completions: короткая память + текущее сообщение
    messages_payload = build_messages_for_openai(user_id, user_text)

    try:
        reply_text = await generate_reply(openai_client, openai_model, messages_payload)
    except Exception:  # на случай сетевых/квотных ошибок
        logging.exception("OpenAI error")
        await message.answer("Не удалось получить ответ от модели. Попробуйте ещё раз позже.")
        return

    # Отправляем ответ пользователю
    await message.answer(reply_text)

    # Добавляем ответ ассистента в память
    memory[user_id].append({"role": "assistant", "content": reply_text})


async def main() -> None:
    global openai_client, openai_model  # noqa: PLW0603

    # Логирование
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # Загружаем переменные из файла .env (если он существует)
    load_env_from_file()

    # Читаем токен бота из ENV
    try:
        bot_token = require_env("BOT_TOKEN")
    except RuntimeError as e:
        logging.error("%s", e)
        raise

    # Читаем ключ OpenAI один раз на старте
    try:
        openai_api_key = require_env("OPENAI_API_KEY")
    except RuntimeError as e:
        logging.error("%s", e)
        raise

    # Инициализируем OpenAI клиент и модель (можно переопределить через ENV MODEL)
    os.environ["OPENAI_API_KEY"] = openai_api_key
    openai_client = OpenAI()
    openai_model = os.getenv("MODEL", "gpt-4o-mini")  # допускается gpt-4

    # Создаём бота и диспетчер
    bot = Bot(
        token=bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)

    # Стартуем лонг-поллинг
    logging.info("Бот запущен. Ожидаю сообщения...")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass
