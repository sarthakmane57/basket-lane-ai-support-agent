import streamlit as st
from support.agent import handle
from support.tools import ToolBox

st.set_page_config(
    page_title="Basket Lane AI Support",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Basket Lane AI Customer Support")
st.caption("Intelligent customer support powered by your AI agent")

# Sidebar
with st.sidebar:
    st.header("Customer Profile")
    customer = st.text_input(
        "Customer email",
        value="riya.patil@example.com"
    ).strip().lower()

    st.divider()
    st.header("Manager Approval")
    st.warning("Demo mode: this control simulates a manager's decision.")
    approval = st.checkbox("Approve eligible refund requests", value=False)

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.toolbox = None
        st.rerun()

# Initialise session
if "messages" not in st.session_state:
    st.session_state.messages = []

if "toolbox" not in st.session_state:
    st.session_state.toolbox = None

if "customer" not in st.session_state:
    st.session_state.customer = customer

if customer != st.session_state.customer:
    st.session_state.messages = []
    st.session_state.toolbox = None
    st.session_state.customer = customer

if not customer or "@" not in customer:
    st.warning("Please enter a valid customer email.")
    st.stop()

if st.session_state.toolbox is None:
    st.session_state.toolbox = ToolBox.from_data(customer)

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
prompt = st.chat_input("How can I help you today?")

if prompt:
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("AI agent is processing your request..."):
            try:
                toolbox = st.session_state.toolbox
                approver = toolbox.approver(approval)

                result = handle(
                    st.session_state.messages,
                    toolbox,
                    approver
                )

                reply = result.get(
                    "reply",
                    "Sorry, something went wrong."
                )

            except Exception as error:
                reply = f"An error occurred: {error}"

            st.markdown(reply)

    st.session_state.messages.append({
        "role": "assistant",
        "content": reply
    })

# Tool activity
with st.sidebar:
    st.divider()
    st.header("Agent Activity")

    if st.session_state.toolbox:
        calls = st.session_state.toolbox.calls

        if calls:
            for call in calls:
                st.write(f"**{call['tool']}**")
                with st.expander("View details"):
                    st.json(call)
        else:
            st.caption("No tools called yet.")
