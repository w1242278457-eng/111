import json
import os
import uuid
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict


@dataclass
class Message:
    id: str
    role: str
    content: str
    timestamp: str
    is_favorited: bool = False


@dataclass
class Conversation:
    id: str
    title: str
    created_at: str
    updated_at: str
    messages: List[Message]


class DataManager:
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.conversations_file = os.path.join(data_dir, "conversations.json")
        self._ensure_data_dir()

    def _ensure_data_dir(self):
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir)

    def _get_timestamp(self) -> str:
        return datetime.now().isoformat()

    def load_conversations(self) -> List[Conversation]:
        if not os.path.exists(self.conversations_file):
            return []
        try:
            with open(self.conversations_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            conversations = []
            for conv_data in data:
                messages = [Message(**msg) for msg in conv_data["messages"]]
                conv = Conversation(
                    id=conv_data["id"],
                    title=conv_data["title"],
                    created_at=conv_data["created_at"],
                    updated_at=conv_data["updated_at"],
                    messages=messages
                )
                conversations.append(conv)
            return conversations
        except Exception:
            return []

    def save_conversations(self, conversations: List[Conversation]):
        try:
            data = []
            for conv in conversations:
                conv_dict = asdict(conv)
                data.append(conv_dict)
            with open(self.conversations_file, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving conversations: {e}")

    def create_conversation(self, title: str = "新对话") -> Conversation:
        conv = Conversation(
            id=str(uuid.uuid4()),
            title=title,
            created_at=self._get_timestamp(),
            updated_at=self._get_timestamp(),
            messages=[]
        )
        return conv

    def add_message(self, conversation: Conversation, role: str, content: str) -> Message:
        message = Message(
            id=str(uuid.uuid4()),
            role=role,
            content=content,
            timestamp=self._get_timestamp(),
            is_favorited=False
        )
        conversation.messages.append(message)
        conversation.updated_at = self._get_timestamp()
        if len(conversation.messages) == 1 and role == "user":
            conversation.title = content[:30] + ("..." if len(content) > 30 else "")
        return message

    def toggle_favorite(self, conversation: Conversation, message_id: str) -> bool:
        for message in conversation.messages:
            if message.id == message_id:
                message.is_favorited = not message.is_favorited
                return message.is_favorited
        return False

    def get_favorites(self, conversations: List[Conversation]) -> List[Dict]:
        favorites = []
        for conv in conversations:
            for msg in conv.messages:
                if msg.is_favorited:
                    favorites.append({
                        "conversation_id": conv.id,
                        "conversation_title": conv.title,
                        "message": msg
                    })
        return favorites

    def delete_conversation(self, conversations: List[Conversation], conversation_id: str) -> List[Conversation]:
        return [conv for conv in conversations if conv.id != conversation_id]
