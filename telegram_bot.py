"""Telegram-бот с admin-only обучением и массовыми обновлениями базы."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set

from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from bot import BotConfig, KnowledgeBot
from sync_site_data import sync_from_site
from trainer import rebuild_index


@dataclass
class TelegramConfig:
    token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    admins_path: Path = Path("admins.json")
    bootstrap_admin_id: int = 6910167987


class AdminStore:
    def __init__(self, config: TelegramConfig) -> None:
        self.config = config
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.config.admins_path.exists():
            with self.config.admins_path.open("w", encoding="utf-8") as f:
                json.dump([self.config.bootstrap_admin_id], f, ensure_ascii=False, indent=2)

    def get_admins(self) -> Set[int]:
        with self.config.admins_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        admins = {int(item) for item in data} if isinstance(data, list) else set()
        admins.add(self.config.bootstrap_admin_id)
        return admins

    def add_admin(self, admin_id: int) -> bool:
        admins = self.get_admins()
        if admin_id in admins:
            return False
        admins.add(admin_id)
        with self.config.admins_path.open("w", encoding="utf-8") as f:
            json.dump(sorted(admins), f, ensure_ascii=False, indent=2)
        return True


class TelegramKnowledgeBot:
    def __init__(self, tg_config: TelegramConfig, kb_config: Optional[BotConfig] = None) -> None:
        self.tg_config = tg_config
        self.admin_store = AdminStore(tg_config)
        self.kb = KnowledgeBot(kb_config or BotConfig())
        self.awaiting_answer: Dict[int, str] = {}

    def is_admin(self, user_id: Optional[int]) -> bool:
        return bool(user_id is not None and user_id in self.admin_store.get_admins())

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user_id = update.effective_user.id if update.effective_user else None
        if self.is_admin(user_id):
            await update.message.reply_text(
                "Привет, админ. Команды: /pending /teach /addadmin /admins /rebuild /syncsite"
            )
        else:
            await update.message.reply_text("Привет! Задайте вопрос на русском языке.")

    async def admins(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_admin(update.effective_user.id if update.effective_user else None):
            await update.message.reply_text("Эта команда доступна только администраторам.")
            return
        await update.message.reply_text(
            "Список админов:\n" + "\n".join(str(a) for a in sorted(self.admin_store.get_admins()))
        )

    async def add_admin(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_admin(update.effective_user.id if update.effective_user else None):
            await update.message.reply_text("Только админ может добавлять админов.")
            return
        if not context.args:
            await update.message.reply_text("Использование: /addadmin <telegram_user_id>")
            return
        try:
            new_admin = int(context.args[0])
        except ValueError:
            await update.message.reply_text("ID администратора должен быть числом.")
            return
        created = self.admin_store.add_admin(new_admin)
        await update.message.reply_text(
            f"Пользователь {new_admin} добавлен в админы." if created else "Этот пользователь уже админ."
        )

    async def pending(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_admin(update.effective_user.id if update.effective_user else None):
            await update.message.reply_text("Просмотр pending доступен только админам.")
            return
        pending_questions = self.kb.list_pending()
        if not pending_questions:
            await update.message.reply_text("Список pending пуст.")
            return
        lines = [f"{i + 1}. {q}" for i, q in enumerate(pending_questions)]
        await update.message.reply_text("Вопросы без ответа:\n" + "\n".join(lines))

    async def teach(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user_id = update.effective_user.id if update.effective_user else None
        chat_id = update.effective_chat.id if update.effective_chat else None
        if not self.is_admin(user_id):
            await update.message.reply_text("Обучение доступно только администраторам.")
            return
        if chat_id is None or not context.args:
            await update.message.reply_text("Использование: /teach <номер_вопроса_из_/pending>")
            return
        try:
            number = int(context.args[0])
        except ValueError:
            await update.message.reply_text("Номер вопроса должен быть целым числом.")
            return
        pending_questions = self.kb.list_pending()
        if number < 1 or number > len(pending_questions):
            await update.message.reply_text("Неверный номер вопроса.")
            return
        self.awaiting_answer[chat_id] = pending_questions[number - 1]
        await update.message.reply_text("Отправьте следующим сообщением правильный ответ.")

    async def rebuild(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_admin(update.effective_user.id if update.effective_user else None):
            await update.message.reply_text("Команда доступна только администраторам.")
            return
        total = rebuild_index(self.kb.trainer_config)
        self.kb.load_state()
        await update.message.reply_text(f"Индекс пересобран. Записей: {total}")

    async def syncsite(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self.is_admin(update.effective_user.id if update.effective_user else None):
            await update.message.reply_text("Команда доступна только администраторам.")
            return
        imported = sync_from_site()
        self.kb.load_state()
        await update.message.reply_text(f"Синхронизация с сайтом завершена. Найдено элементов: {imported}")

    async def handle_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if update.message is None or update.message.text is None:
            return
        text = update.message.text.strip()
        user_id = update.effective_user.id if update.effective_user else None
        chat_id = update.effective_chat.id if update.effective_chat else None

        if chat_id is not None and chat_id in self.awaiting_answer:
            if not self.is_admin(user_id):
                await update.message.reply_text("Только админ может завершить обучение.")
                return
            question = self.awaiting_answer.pop(chat_id)
            entry = self.kb.add_answer_for_question(question, text)
            await update.message.reply_text(f"Ответ сохранён (id={entry['id']}).")
            return

        answer, similarity, matched = self.kb.handle_question(text)
        if matched is None:
            await update.message.reply_text(
                "Я пока не знаю ответа на этот вопрос."
                if not self.is_admin(user_id)
                else "Я не знаю ответа. Вопрос добавлен в pending."
            )
            return
        await update.message.reply_text(f"{answer}\n\n(уверенность: {similarity:.3f})")

    def run(self) -> None:
        if not self.tg_config.token:
            raise RuntimeError("Не задан TELEGRAM_BOT_TOKEN")
        app = Application.builder().token(self.tg_config.token).concurrent_updates(True).build()
        app.add_handler(CommandHandler("start", self.start))
        app.add_handler(CommandHandler("admins", self.admins))
        app.add_handler(CommandHandler("addadmin", self.add_admin))
        app.add_handler(CommandHandler("pending", self.pending))
        app.add_handler(CommandHandler("teach", self.teach))
        app.add_handler(CommandHandler("rebuild", self.rebuild))
        app.add_handler(CommandHandler("syncsite", self.syncsite))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text))
        app.run_polling(close_loop=False)


if __name__ == "__main__":
    TelegramKnowledgeBot(TelegramConfig()).run()
