import streamlit as st
import os
import sys
from data_manager import DataManager, Conversation, Message

st.set_page_config(
    page_title="MiniMind 对话助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stChatMessage {
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.5rem;
    }
    .sidebar .sidebar-content {
        background-color: #f8f9fa;
    }
    .favorite-btn {
        cursor: pointer;
        font-size: 1.2rem;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        border: none;
        background: transparent;
    }
    .favorite-btn:hover {
        background-color: #f0f0f0;
    }
    .conversation-item {
        padding: 0.75rem;
        border-radius: 8px;
        margin-bottom: 0.25rem;
        cursor: pointer;
        transition: background-color 0.2s;
    }
    .conversation-item:hover {
        background-color: #e9ecef;
    }
    .conversation-item.active {
        background-color: #007bff;
        color: white;
    }
    .delete-btn {
        color: #dc3545;
        cursor: pointer;
        padding: 0.2rem 0.5rem;
        border-radius: 5px;
        border: none;
        background: transparent;
        font-size: 0.9rem;
    }
    .delete-btn:hover {
        background-color: #f8d7da;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    if "data_manager" not in st.session_state:
        st.session_state.data_manager = DataManager()
    
    if "conversations" not in st.session_state:
        st.session_state.conversations = st.session_state.data_manager.load_conversations()
    
    if "current_conversation_id" not in st.session_state:
        if st.session_state.conversations:
            st.session_state.current_conversation_id = st.session_state.conversations[0].id
        else:
            new_conv = st.session_state.data_manager.create_conversation()
            st.session_state.conversations.append(new_conv)
            st.session_state.current_conversation_id = new_conv.id
            st.session_state.data_manager.save_conversations(st.session_state.conversations)
    
    if "show_favorites" not in st.session_state:
        st.session_state.show_favorites = False


def get_current_conversation() -> Conversation:
    for conv in st.session_state.conversations:
        if conv.id == st.session_state.current_conversation_id:
            return conv
    return st.session_state.conversations[0] if st.session_state.conversations else None


def generate_response(user_input: str, conversation: Conversation) -> str:
    """
    模型推理接口 - 目前使用简单的模拟回复
    后续可以接入实际的 MiniMind 模型推理逻辑
    """
    history_messages = []
    for msg in conversation.messages:
        if msg.role != "system":
            history_messages.append({"role": msg.role, "content": msg.content})
    
    history_messages.append({"role": "user", "content": user_input})
    
    try:
        model_dir = detect_model_directory()
        if model_dir:
            from model_inference import get_model_response
            response = get_model_response(
                user_input=user_input,
                history=history_messages[:-1],
                model_dir=model_dir
            )
            return response
    except Exception as e:
        st.warning(f"模型推理失败，使用默认回复: {str(e)}")
    
    responses = {
        "你好": "你好！我是 MiniMind，一个轻量级的 AI 助手。有什么我可以帮助你的吗？",
        "你是谁": "我是 MiniMind，一个由开源项目训练的轻量级语言模型。我可以帮助你回答问题、进行对话。",
        "谢谢": "不客气！如果还有其他问题，随时可以问我。",
        "再见": "再见！祝你有美好的一天！",
        "你有什么特长": "我是一个轻量级的语言模型，擅长进行简单的对话、回答基础问题。虽然我体积小，但我经过了完整的训练流程。",
        "天空为什么是蓝色的": "天空之所以看起来是蓝色的，是因为太阳光进入大气层后，短波长的蓝光更容易被空气分子散射（瑞利散射）。蓝光的波长比红光短，散射能力约是红光的10倍，因此人眼从各个方向接收到的散射光中蓝光占主导。",
        "机器学习": "机器学习是人工智能的一个重要分支，它通过数据训练模型，使系统能够自动学习规律，并在分类、预测、推荐、自然语言处理等任务中持续改进效果。核心思想是让计算机从数据中学习，而不是依赖明确的规则编程。",
        "中国美食": "中国美食文化博大精深，各地都有特色美食。例如：\n\n- **北京烤鸭**：皮脆肉嫩，搭配薄饼和甜面酱\n- **四川火锅**：麻辣鲜香，食材丰富\n- **广东早茶**：精致点心，虾饺、烧卖等\n- **兰州拉面**：汤清面劲，牛肉鲜香\n- **小笼包**：皮薄馅大，汤汁鲜美\n\n你想了解哪个地区的美食呢？",
    }
    
    for key, value in responses.items():
        if key in user_input:
            return value
    
    return f"收到你的消息：「{user_input}」\n\n这是一个模拟回复。当你接入实际的 MiniMind 模型后，这里会显示模型的真实回复。\n\n当前对话已保存到历史记录中，你可以通过左侧边栏查看和切换。"


def render_sidebar():
    with st.sidebar:
        st.title("🤖 MiniMind")
        st.markdown("---")
        
        if st.button("➕ 新建对话", use_container_width=True, type="primary"):
            new_conv = st.session_state.data_manager.create_conversation()
            st.session_state.conversations.insert(0, new_conv)
            st.session_state.current_conversation_id = new_conv.id
            st.session_state.data_manager.save_conversations(st.session_state.conversations)
            st.rerun()
        
        st.markdown("---")
        
        tab1, tab2 = st.tabs(["📜 对话历史", "⭐ 收藏"])
        
        with tab1:
            st.subheader("对话历史")
            if not st.session_state.conversations:
                st.info("暂无对话记录")
            else:
                for conv in st.session_state.conversations:
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        is_active = conv.id == st.session_state.current_conversation_id
                        btn_type = "primary" if is_active else "secondary"
                        if st.button(
                            conv.title[:20] + ("..." if len(conv.title) > 20 else ""),
                            key=f"conv_{conv.id}",
                            use_container_width=True,
                            type=btn_type
                        ):
                            st.session_state.current_conversation_id = conv.id
                            st.rerun()
                    with col2:
                        if st.button("🗑️", key=f"del_{conv.id}", help="删除对话"):
                            st.session_state.conversations = st.session_state.data_manager.delete_conversation(
                                st.session_state.conversations, conv.id
                            )
                            if st.session_state.conversations:
                                st.session_state.current_conversation_id = st.session_state.conversations[0].id
                            st.session_state.data_manager.save_conversations(st.session_state.conversations)
                            st.rerun()
        
        with tab2:
            st.subheader("收藏内容")
            favorites = st.session_state.data_manager.get_favorites(st.session_state.conversations)
            if not favorites:
                st.info("暂无收藏内容")
            else:
                for idx, fav in enumerate(favorites):
                    msg = fav['message']
                    conv_title = fav['conversation_title']
                    msg_preview = msg.content[:40] + ("..." if len(msg.content) > 40 else "")
                    role_icon = "👤" if msg.role == "user" else "🤖"
                    timestamp = msg.timestamp[:10]
                    
                    expander_title = f"{role_icon} [{timestamp}] {msg_preview}"
                    
                    with st.expander(expander_title, expanded=False):
                        st.markdown(f"**对话标题**: {conv_title}")
                        st.markdown(f"**发送者**: {msg.role}")
                        st.markdown(f"**内容**: {msg.content}")
                        st.markdown(f"**收藏时间**: {msg.timestamp[:19]}")
                        
                        col1, col2 = st.columns([1, 1])
                        with col1:
                            if st.button("跳转到对话", key=f"goto_{msg.id}"):
                                st.session_state.current_conversation_id = fav["conversation_id"]
                                st.rerun()
                        with col2:
                            if st.button("取消收藏", key=f"unfav_{msg.id}"):
                                current_conv = None
                                for conv in st.session_state.conversations:
                                    if conv.id == fav["conversation_id"]:
                                        current_conv = conv
                                        break
                                if current_conv:
                                    st.session_state.data_manager.toggle_favorite(current_conv, msg.id)
                                    st.session_state.data_manager.save_conversations(st.session_state.conversations)
                                    st.rerun()
        
        st.markdown("---")
        st.caption("MiniMind v1.0 | 轻量级 AI 对话助手")


def render_chat_area():
    current_conv = get_current_conversation()
    
    if not current_conv:
        st.info("开始一个新对话吧！")
        return
    
    st.title(f"💬 {current_conv.title}")
    st.markdown("---")
    
    chat_container = st.container()
    
    with chat_container:
        for msg in current_conv.messages:
            col1, col2 = st.columns([15, 1])
            with col1:
                with st.chat_message(msg.role):
                    st.markdown(msg.content)
            with col2:
                fav_icon = "⭐" if msg.is_favorited else "☆"
                if st.button(
                    fav_icon,
                    key=f"fav_{msg.id}",
                    help="收藏" if not msg.is_favorited else "取消收藏"
                ):
                    st.session_state.data_manager.toggle_favorite(current_conv, msg.id)
                    st.session_state.data_manager.save_conversations(st.session_state.conversations)
                    st.rerun()
    
    if prompt := st.chat_input("输入你的消息..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        
        st.session_state.data_manager.add_message(current_conv, "user", prompt)
        st.session_state.data_manager.save_conversations(st.session_state.conversations)
        
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                response = generate_response(prompt, current_conv)
                st.markdown(response)
        
        st.session_state.data_manager.add_message(current_conv, "assistant", response)
        st.session_state.data_manager.save_conversations(st.session_state.conversations)
        
        st.rerun()


def detect_model_directory() -> str:
    possible_dirs = [
        "./minimind-3",
        "./model",
        "./models",
        "./checkpoints",
    ]
    import glob
    for base_dir in possible_dirs:
        if os.path.exists(base_dir):
            safetensors = glob.glob(os.path.join(base_dir, "*.safetensors"))
            bin_files = glob.glob(os.path.join(base_dir, "*.bin"))
            pth_files = glob.glob(os.path.join(base_dir, "*.pth"))
            if safetensors or bin_files or pth_files:
                return base_dir
    return None


def main():
    init_session_state()
    
    model_dir = detect_model_directory()
    if model_dir:
        st.sidebar.success(f"✅ 检测到模型目录: {model_dir}")
    
    render_sidebar()
    render_chat_area()


if __name__ == "__main__":
    main()
