import streamlit as st
from huggingface_hub import InferenceClient

# --- Page Configuration ---
st.set_page_config(
    page_title="Hugging Face AI Assistant",
    page_icon="🤗",
    layout="centered"
)

# --- Sidebar: Configuration ---
with st.sidebar:
    st.title("Settings ⚙️")
    st.markdown("---")
    hf_token = st.text_input(
        "Hugging Face API Token",
        type="password",
        placeholder="hf_...",
        help="Paste your 'Read' token from Hugging Face Settings."
    )
    model_id = st.selectbox(
        "Choose Model",
        [
            "mistralai/Mistral-7B-Instruct-v0.3",
            "meta-llama/Llama-3.2-3B-Instruct",
            "microsoft/Phi-3-mini-4k-instruct",
            "Qwen/Qwen2.5-7B-Instruct"
        ],
        index=0
    )
    st.markdown("---")
    if st.button("Clear Chat History"):
        st.session_state.messages = []
        st.rerun()

# --- App Header ---
st.title("ByteMatrix AI Assistant⚡🤖")
st.caption(f"Running: **{model_id}**")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything..."):
    if not hf_token:
        st.info("Please enter your Hugging Face API Token (hf_...) in the sidebar.", icon="🔑")
        st.stop()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        try:
            client = InferenceClient(model=model_id, token=hf_token)
            stream = client.chat_completion(
                messages=[
                    {"role": m["role"], "content": m["content"]}
                    for m in st.session_state.messages
                ],
                max_tokens=1000,
                stream=True,
            )
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")
            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content": full_response})
        except Exception as e:
            error_str = str(e)
            if "401" in error_str:
                st.error("Invalid Token! Please verify your Hugging Face API key.")
            elif "503" in error_str:
                st.warning("Model is currently loading or busy. Please wait 10 seconds and try again.")
            else:
                st.error(f"An error occurred: {error_str}")

st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        color: grey;
        text-align: center;
        font-size: 0.8rem;
        padding: 5px;
    }
    </style>
    <div class="footer">Built with Streamlit & Hugging Face</div>
    """,
    unsafe_allow_html=True
)
