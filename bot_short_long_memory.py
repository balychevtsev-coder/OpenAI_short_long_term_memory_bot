import asyncio
import os
import logging
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, TypedDict

from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, Document
from aiogram.filters import CommandStart
from aiogram.enums.parse_mode import ParseMode
from aiogram.client.default import DefaultBotProperties

from openai import OpenAI
import chromadb

try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None

try:
    import docx  # type: ignore  # python-docx
except Exception:
    docx = None


# -----------------------------
# Общие настройки и утилиты
# -----------------------------

MAX_HISTORY_MESSAGES = 10  # короткая память: последние N реплик
PERSIST_DIR = "./memory"   # папка для ChromaDB (длинная память)
UPLOADS_DIR = "./uploads"  # папка для загруженных файлов


class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


# Короткая память: user_id -> deque последних сообщений
short_memory: Dict[int, Deque[ChatMessage]] = defaultdict(
    lambda: deque(maxlen=MAX_HISTORY_MESSAGES)
)

# Глобальный OpenAI клиент и модели
openai_client: Optional[OpenAI] = None
short_model: str = "gpt-4o-mini"
long_chat_model: str = "gpt-4o-mini"
embed_model: str = "text-embedding-3-small"

# Маршрутизатор aiogram 3.x
router = Router()


def load_env_from_file(path: str = ".env") -> None:
    """Простая загрузка переменных из файла .env формата KEY=VALUE."""
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def require_env(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Требуется переменная окружения {var_name} (проверьте файл .env)")
    return value


def ensure_dirs() -> None:
    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    Path(UPLOADS_DIR).mkdir(parents=True, exist_ok=True)


# -----------------------------
# КОРОТКАЯ ПАМЯТЬ (history buffer)
# -----------------------------

def build_short_history_messages(user_id: int, user_text: str) -> List[ChatMessage]:
    """Формируем массив сообщений для короткой памяти."""
    history = list(short_memory[user_id])

    system_prompt: ChatMessage = {
        "role": "system",
        "content": "Ты — дружелюбный и лаконичный помощник. Отвечай по делу.",
    }

    return [system_prompt, *history, {"role": "user", "content": user_text}]


async def generate_chat_reply(
    client: OpenAI, model: str, messages: List[ChatMessage]
) -> str:
    """Ответ из Chat Completions (асинхронно через отдельный поток)."""
    completion = await asyncio.to_thread(
        client.chat.completions.create,
        model=model,
        messages=messages,
        temperature=0.7,
        max_tokens=500,
    )
    return completion.choices[0].message.content or ""


@router.message(CommandStart())
async def handle_start(message: Message) -> None:
    """Приветствие и инструкция по режимам."""
    await message.answer(
        "Привет! Я бот с короткой и длинной памятью.\n\n"
        "🧠 *Короткая память*: просто пиши текст — я помню последние 10 сообщений нашего диалога.\n"
        "📚 *Длинная память по документам*:\n"
        "  1) Отправь PDF/TXT/DOCX файлом.\n"
        "  2) После индексации задай вопрос командой `/ask твой вопрос`.\n",
        parse_mode="Markdown",
    )


@router.message(F.text & F.text.startswith("/ask"))
async def handle_long_question(message: Message) -> None:
    """Вопрос к длинной памяти по документам: команда /ask текст_вопроса."""
    if openai_client is None:
        await message.answer("OpenAI клиент не инициализирован. Проверьте OPENAI_API_KEY в .env.")
        return

    user_id = message.from_user.id if message.from_user else 0
    text = message.text or ""
    question = text[len("/ask") :].strip()

    if not question:
        await message.answer("Используй формат: `/ask твой вопрос по документам`.", parse_mode="Markdown")
        return

    # Находим релевантный контекст в векторной базе
    try:
        context_chunks = retrieve_context(openai_client, user_id, question, top_k=5)
    except Exception:
        logging.exception("Retrieve error")
        await message.answer("Ошибка поиска по базе. Попробуйте позже.")
        return

    if not context_chunks:
        await message.answer("Контекст не найден. Сначала загрузите документ (PDF/TXT/DOCX).")
        return

    # Формируем ответ строго по контексту
    try:
        reply = await answer_question(openai_client, context_chunks, question)
    except Exception:
        logging.exception("OpenAI Chat error (long memory)")
        await message.answer("Не удалось получить ответ от модели.")
        return

    await message.answer(reply)


@router.message(F.text & ~F.text.startswith("/ask"))
async def handle_short_text(message: Message) -> None:
    """Обычный диалог с короткой памятью (history buffer)."""
    if openai_client is None:
        await message.answer("OpenAI клиент не инициализирован. Проверьте OPENAI_API_KEY в .env.")
        return

    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text or ""

    # Обновляем память: добавляем сообщение пользователя
    short_memory[user_id].append({"role": "user", "content": user_text})

    # Строим вход для Chat Completions: короткая память + текущее сообщение
    messages_payload = build_short_history_messages(user_id, user_text)

    try:
        reply_text = await generate_chat_reply(openai_client, short_model, messages_payload)
    except Exception:
        logging.exception("OpenAI error (short memory)")
        await message.answer("Не удалось получить ответ от модели. Попробуйте ещё раз позже.")
        return

    # Отправляем ответ пользователю
    await message.answer(reply_text)

    # Добавляем ответ ассистента в память
    short_memory[user_id].append({"role": "assistant", "content": reply_text})


# -----------------------------
# ДЛИННАЯ ПАМЯТЬ (документы + ChromaDB)
# -----------------------------

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Разбиваем текст на пересекающиеся чанки ~chunk_size символов."""
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def load_document(file_path: str) -> List[str]:
    """Загружает документ (PDF/TXT/DOCX), извлекает текст и возвращает чанки."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    text = ""

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        if PdfReader is None:
            raise RuntimeError("Для PDF требуется пакет pypdf. Установите: pip install pypdf")
        reader = PdfReader(str(path))
        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        text = "\n".join(pages_text)
    elif suffix in (".docx", ".doc"):
        if docx is None:
            raise RuntimeError("Для DOCX требуется пакет python-docx. Установите: pip install python-docx")
        document = docx.Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs)
    else:
        raise RuntimeError("Поддерживаются только PDF, TXT, DOCX")

    return chunk_text(text, 500, 50)


def get_chroma_collection() -> "chromadb.api.models.Collection.Collection":
    """Возвращает/создаёт Chroma коллекцию с персистентным хранилищем."""
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = client.get_or_create_collection(
        name="long_memory",
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def embed_texts(client: OpenAI, texts: List[str]) -> List[List[float]]:
    """Получаем эмбеддинги для списка текстов с помощью OpenAI Embeddings API."""
    if not texts:
        return []
    resp = client.embeddings.create(model=embed_model, input=texts)
    return [d.embedding for d in resp.data]


def embed_chunks(client: OpenAI, user_id: int, doc_id: str, chunks: List[str]) -> int:
    """Вычисляет эмбеддинги чанков и сохраняет их в Chroma с метаданными."""
    if not chunks:
        return 0
    collection = get_chroma_collection()
    embeddings = embed_texts(client, chunks)

    ids = [f"{user_id}:{doc_id}:{i}:{uuid.uuid4().hex}" for i in range(len(chunks))]
    metadatas = [
        {"user_id": str(user_id), "doc_id": doc_id, "chunk_index": i}
        for i in range(len(chunks))
    ]
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
    return len(chunks)


def retrieve_context(
    client: OpenAI, user_id: int, question: str, top_k: int = 5, doc_id: Optional[str] = None
) -> List[str]:
    """Находит релевантные фрагменты из Chroma по вопросу пользователя."""
    collection = get_chroma_collection()
    q_emb = embed_texts(client, [question])[0]

    where: Dict[str, object] = {"user_id": str(user_id)}
    if doc_id:
        where["doc_id"] = doc_id

    result = collection.query(query_embeddings=[q_emb], n_results=top_k, where=where)
    docs = result.get("documents") or []
    if not docs:
        return []
    return docs[0]


async def answer_question(
    client: OpenAI, context_chunks: List[str], question: str
) -> str:
    """Формирует ответ через OpenAI Chat Completions, строго опираясь на контекст."""
    system_prompt = (
        "Ты — помощник по документам. Отвечай ТОЛЬКО на основе предоставленного контекста. "
        "Если информации недостаточно, ответь: 'Не нашёл ответа в документе.'"
    )

    context_text = "\n\n".join(f"Фрагмент {i+1}:\n{c}" for i, c in enumerate(context_chunks)) or ""

    messages: List[ChatMessage] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Контекст:\n{context_text}\n\nВопрос: {question}"},
    ]

    completion = await asyncio.to_thread(
        client.chat.completions.create,
        model=long_chat_model,
        messages=messages,
    )
    return completion.choices[0].message.content or ""


@router.message(F.document)
async def handle_document(message: Message, bot: Bot) -> None:
    """Загрузка файла: сохраняем, индексируем, заносим в Chroma (длинная память)."""
    if openai_client is None:
        await message.answer("OpenAI клиент не инициализирован. Проверьте OPENAI_API_KEY в .env.")
        return

    user_id = message.from_user.id if message.from_user else 0
    doc: Document = message.document

    ensure_dirs()
    user_dir = Path(UPLOADS_DIR) / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)

    file_name = doc.file_name or f"file_{uuid.uuid4().hex}"
    save_path = user_dir / file_name

    # Скачиваем файл через HTTP
    try:
        file_info = await bot.get_file(doc.file_id)
        file_url = f"https://api.telegram.org/file/bot{bot.token}/{file_info.file_path}"

        import aiohttp

        async with aiohttp.ClientSession() as session:
            async with session.get(file_url) as resp:
                resp.raise_for_status()
                data = await resp.read()
        save_path.write_bytes(data)
    except Exception:
        logging.exception("File download error")
        await message.answer("Не удалось скачать файл. Попробуйте ещё раз.")
        return

    # Загружаем и чанкуем документ
    try:
        chunks = load_document(str(save_path))
    except Exception as e:
        await message.answer(str(e))
        return

    if not chunks:
        await message.answer("Не удалось извлечь текст из документа.")
        return

    # Вставляем эмбеддинги в Chroma
    doc_id = uuid.uuid4().hex
    try:
        count = embed_chunks(openai_client, user_id, doc_id, chunks)
    except Exception:
        logging.exception("Embedding/Chroma error")
        await message.answer("Ошибка при сохранении в векторную базу.")
        return

    await message.answer(
        f"Документ сохранён и проиндексирован. Чанков: {count}.\n"
        f"Теперь задай вопрос командой `/ask твой вопрос`.",
        parse_mode="Markdown",
    )


# -----------------------------
# Запуск бота
# -----------------------------

async def main() -> None:
    global openai_client, short_model, long_chat_model, embed_model  # noqa: PLW0603

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ensure_dirs()

    # Загружаем переменные окружения из .env (если он есть)
    load_env_from_file()

    bot_token = require_env("BOT_TOKEN")
    openai_api_key = require_env("OPENAI_API_KEY")

    # Инициализация OpenAI клиента и моделей
    os.environ["OPENAI_API_KEY"] = openai_api_key
    openai_client = OpenAI()
    short_model = os.getenv("MODEL", "gpt-3.5-turbo")
    long_chat_model = os.getenv("CHAT_MODEL", short_model)
    embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")

    # Создаём бота и диспетчер
    bot = Bot(
        token=bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = Dispatcher()
    dp.include_router(router)

    logging.info("Комбинированный бот (короткая + длинная память) запущен. Ожидаю сообщения...")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass


