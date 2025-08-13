import streamlit as st
import requests 
from utils import logger_config, util
import pandas as pd
import plotly.io as pio
import uuid


# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

ui_logger = logger_config.setup_logger("ui", "logs/ui")

UPLOAD_ENDPOINT = "http://127.0.0.1:8000/upload-csv/" 
CHAT_FOR_DATA_VIZ_ENDPOINT = "http://127.0.0.1:8000/chat-for-data-visualization/"



if "thread_id" not in st.session_state:
    st.session_state['thread_id'] = str(uuid.uuid4())


#--------------------------Setup the App layout--------------------------------
st.set_page_config(layout="wide")

# Add custom padding with css 
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        padding-left: 2rem;
        padding-right: 2rem;
        }
        </style>

""",
unsafe_allow_html=True
)




# Sidebar title with margin for spacing
st.sidebar.markdown(
    """
    <div style=
    "margin-bottom: 50px; 
    font-size: 24px; 
    font-weight: bold;
    ">
    📊 Data Viz Assistant
    </div
    """,
      unsafe_allow_html=True
    )


# Inject custom CSS
st.markdown("""
    <style>
        /* Hide 'Drag and drop file here' and 'Max size' hints */
        [data-testid="stFileUploader"] section {
            # display: none;
        }

        /* Optional: reduce uploader box height */
        [data-testid="stFileUploader"] {
            padding: 0;
            margin-top: -10px;
            margin-bottom: 10px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
  /* Sidebar fixed on left */
  [data-testid="stSidebar"] {
      position: fixed !important;
      top: 0;
      left: 0;
      width: 500px !important;
      height: 100vh !important;
      overflow-y: auto;
      padding: 1rem;
      background-color: #101000;
      z-index: 1000;
      transition: width 0.3s ease;
  }

  /* Push main container right */
  [data-testid="stAppViewContainer"] {
      margin-left: 500px !important;
      padding: 1rem;
      transition: margin-left 0.3s ease;
      max-width: calc(100vw - 500px);
  }

  /* Limit and center chat window content */
  [data-testid="stAppViewContainer"] > div:first-child {
      max-width: 900px;
      margin: 0 auto;
      width: 100%;
  }


  /* Limit chat message and input widths */
  .stChatMessage, .stChatInput {
      max-width: 900px !important;
      margin-left: auto !important;
      margin-right: auto !important;
  }

  /* Medium screen adjustments */
  @media (max-width: 900px) {
      [data-testid="stSidebar"] {
          width: 300px !important;
      }
      [data-testid="stAppViewContainer"] {
          margin-left: 300px !important;
          max-width: calc(100vw - 300px);
      }
      .stChatMessage, .stChatInput {
          max-width: 600px !important;
      }
  }
 /* Center and limit charts */
  .stPlotlyChart {
      max-width: 700px !important;
      margin-left: 20;
      margin-right: 20;
      

  /* Small screen: hide sidebar and full width */
  @media (max-width: 600px) {
      [data-testid="stSidebar"] {
          display: none !important;
      }
      [data-testid="stAppViewContainer"] {
          margin-left: 0 !important;
          max-width: 100vw;
          padding: 1rem;
      }
      [data-testid="stAppViewContainer"] > div:first-child {
          max-width: 100vw;
          margin: 0;
      }
      .stChatMessage, .stChatInput {
          max-width: 100vw !important;
          margin: 0 !important;
      }
  }
</style>
""", unsafe_allow_html=True)



uploaded_file = st.sidebar.file_uploader("", type=["csv"], label_visibility="collapsed", width=500)
if uploaded_file:
    if uploaded_file.size > 2 * 1024 * 1024:
        st.error("❌ File too large! Max allowed size is 2MB.")
    else:
        # if st.sidebar.button("Upload"):
        files = {"file": (uploaded_file.name, uploaded_file.getvalue())}

        try:
            response = requests.post(UPLOAD_ENDPOINT, files=files)
            if response.status_code == 200:
                upload_result = response.json()
                filepath = upload_result.get("filepath")

                # Store in session_state for the later use
                st.session_state['uploaded_filepath'] = filepath

                st.sidebar.success("✅ File uploaded successfully!", width=500)
                # st.json(response.json())
            else:
                st.error(f"❌ Upload failed: {response.status_code} - {response.text}")
        except requests.exceptions.ConnectionError:
            st.error("X Could not connect to server. ")
        except Exception as e:
            st.error(f"❌str(e)")


user_input = st.chat_input("Type here")

# st.session_state -> dict 
if "message_history" not in st.session_state:
    st.session_state["message_history"] = []



filepath  = st.session_state.get("uploaded_filepath", None)


# define a function to display a dataframe in UI
if filepath:
    df = pd.read_csv(filepath)
else:
    df = None

# with chart_col:
st.sidebar.dataframe(df.head(5)if df is not None else df)

# Define a function  to call chat_for_data_viz_api
def call_chat_api(user_instruction, thread_id, filepath=None):
    params={
        "user_instruction": user_instruction,
        "thread_id": thread_id,
    } 

    if filepath:
        params["filepath"] = filepath 

    try:
        response = requests.get(CHAT_FOR_DATA_VIZ_ENDPOINT, params=params)

        try:
            json_response = response.json()
        except Exception:
            json_response = None

        if json_response is not None:
            return {
                "status_code": response.status_code,
                "json": json_response
            }
    #     if response.status_code == 200:
    #         return  response.json()
        else:
            ui_logger.error(f"API Error: {response.status_code} - {response.text}")
            st.error(f"API Error: {response.status_code} - {response.text}")
            return None
    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error: {str(e)}")
        return None




# Loading the conversation history.
for message in st.session_state['message_history']:
    with st.chat_message(message["role"]):
        st.text(message["content"])


if user_input:
    # First add the user message to message history
    st.session_state["message_history"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.text(user_input)

    # Call chat_message API 
    
    thread_id = st.session_state['thread_id']
    
    api_result  = call_chat_api(user_input, thread_id, filepath)

    if api_result:
        status = api_result["status_code"]
        data = api_result['json']

        if status == 200:
            # Success Case 

            if "response" in data:
                ai_response = data["response"]
                st.session_state["message_history"].append({"role": "assistant", "content": ai_response })
            
                with st.chat_message("assistant"):
                    st.text(ai_response)

            elif "visualization_chat_message" in  data and "visualization_code" in data:
                ai_response = data["visualization_chat_message"]
                st.session_state["message_history"].append({"role": "assistant", "content":ai_response}) 

                with st.chat_message("assistant"):
                    st.text(ai_response)

                fig = pio.from_json(data['visualization_code'])
                st.plotly_chart(fig)

        else:
            # Error case - format message nicely 
            friendly_message = util.handle_backend_response(data)
            st.session_state["message_history"].append({"role":"assistant", "content": friendly_message})
            with st.chat_message("assistant"):
                st.text(friendly_message)
