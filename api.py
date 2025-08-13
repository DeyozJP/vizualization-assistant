from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse

import subprocess 
import threading

import os 
import plotly.io as pio
from fastapi.responses import HTMLResponse
from starlette.middleware.wsgi import WSGIMiddleware
import httpx

from utils import util

from graphs import workflow 
from langchain_core.messages import HumanMessage, AIMessage
from utils.exceptions import (
    NoFileFoundException, 
    NoColumnFoundException,
    NoChartFoundError,
    MissingChartException,
    ClearChartException,
    NoValueFoundException
)


def run_streamlit():
    subprocess.run(
        ["streamlit", "run", "./streamlit_app.py", 
         "--server.port", "8501", 
         "--server.headless", "true",
         "--server.address", "0.0.0.0"]
    )
threading.Thread(target=run_streamlit, daemon=True).start()


THREADS = {}
app = FastAPI() 

# def create_streamlit_app():
#     # Arguments to simulate command line args for streamlit run
#     sys.argv = ["streamlit", "run", "app/streamlit_app.py", 
#          "--server.port", "8501", 
#          "--server.headless", "true",
#          "--server.address", "127.0.0.1"]
    
#     # Create the streamlit WSGI app 
#     wsgi_app = stb.run_command("run", "app/streamlit_app.py", args=["--server.headless", "true"])
#     return wsgi_app

# streamlit_app = create_streamlit_app()

# Mount Streamlit app as /streamlit 

# app.mount("/streamlit", WSGIMiddleware(streamlit_app))


# Add a reverse proxy route in FASTAPI  (using httpx to proxy)
@app.api_route("/streamlit", methods=["GET", "POST"])
async def proxy_streamlit_root(request: Request):
    client = httpx.AsyncClient()
    url = f"http://0.0.0.0:8501/"
    headers = dict(request.headers)
    body = await request.body()
    resp = await client.request(request.method, 
                                url, 
                                headers=headers, 
                                content=body, 
                                params=request.query_params,
                                )
    content = resp.content

    headers = dict(resp.headers)
    headers.pop("content-encoding", None)
    headers.pop("transfer-encoding", None)
    headers.pop("content-length", None)
    
    return StreamingResponse(iter([content]), status_code=resp.status_code, headers=resp.headers)

@app.api_route("/streamlit/{path:path}", methods=["GET", "POST"])
async def proxy_streamlit(request: Request, path: str):
    client = httpx.AsyncClient()
    url = f"http://0.0.0.0:8501/{path}"
    headers = dict(request.headers)
    body = await request.body()
    resp = await client.request(request.method, 
                                url, 
                                headers=headers, 
                                content=body, 
                                params=request.query_params,
                                )
    
    content = resp.content  # Read entire content once

    # Filter out headers that are not allowed in StreamingResponse (optional)
    headers = dict(resp.headers)
    headers.pop("content-encoding", None)
    headers.pop("transfer-encoding", None)
    headers.pop("content-length", None)

   
    return StreamingResponse(iter([content]), status_code=resp.status_code, headers=resp.headers)

@app.get("/streamlit-embed", response_class=HTMLResponse)
def streamlit_embed():
    return """ 
            <iframe src="http://127.0.0.1:8501" width="100%" height="1300" style="border:none;"></iframe>

        """


MAX_FILE_SIZE = 2 * 1024 *1024
UPLOAD_DIR = "uploads"

os.makedirs(UPLOAD_DIR, exist_ok=True)
@app.get("/")
def read_root():
    return{"message": "This is Chatbot to assist datavizualization in plotly"}


# Create a upload endpoint 
@app.post("/upload-csv/")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only csv files are allowed.")
    
    # Read file into the memory (Less than 2MB check)
    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Must be under 2MB.")
    
    # Save file to the disk 
    filepath = os.path.join(UPLOAD_DIR, file.filename)

    with open(filepath, "wb") as f:
        f.write(contents)

    return {
        "message": "File uploaded successfully",
        "filename": file.filename,
        "filepath": filepath
    }
    
# Create workflow endpoint 
@app.get("/chat-for-data-visualization/")
def chat_endpoint(user_instruction: str, thread_id: str, filepath: str = None,):
    # Restore or create chat histort for thread_id 

    if thread_id not in THREADS:
        THREADS[thread_id] = {
            "messages": [],
            "general_chat_messages": [], 
            "last_chart_instruction": None
        }
    
    THREADS[thread_id]['messages'].append(HumanMessage(content=user_instruction))
    THREADS[thread_id]['general_chat_messages'].append(HumanMessage(content=user_instruction))

    initial_state = {
        "messages": THREADS[thread_id]["messages"],
        "general_chat_messages": THREADS[thread_id]["general_chat_messages"]
        
    }

    if THREADS[thread_id]["last_chart_instruction"]:
        initial_state["updated_parsed_instruction"] = THREADS[thread_id]["last_chart_instruction"]
    

    config = {"configurable": {"thread_id": thread_id}}


    try:
        response = workflow.workflow(filepath).invoke(initial_state, config=config)

        if not response:
            raise HTTPException(status_code=204, detail="Query execution failed.")
        
        initial_state.update(response)

        # print(initial_state)

        
        if initial_state['decision'] == 0:
            # Append AIMessage with the latest general chat messat (the response)
            ai_message = AIMessage(content=initial_state['general_chat_messages'][-1].content)
            THREADS[thread_id]['general_chat_messages'].append(ai_message)
            return {
                "response": initial_state["general_chat_messages"][-1].content
            }
        
        else:
            # For visualization case, append the last messages in AI reply
            updated_chart = initial_state.get("updated_parsed_instruction")
            
            if updated_chart:
                THREADS[thread_id]["last_chart_instruction"] = updated_chart

            ai_message = AIMessage(content=initial_state['messages'][-1].content)
            THREADS[thread_id]['messages'].append(ai_message)

            return {
                "visualization_chat_message": initial_state["messages"][-1].content,
                "visualization_code": initial_state['visualization_code']
            }

    except NoFileFoundException as e:
        return {
            "response": str(e)
            }
    
    except NoColumnFoundException as e:
        return JSONResponse(
            status_code=400,
            content={
                "error": str(e),
                "type": "NoColumnFoundException",
                "available_columns": e.available_columns
            }
        )
    
    except NoValueFoundException as e:
        return JSONResponse(
            status_code=400,
            content={
                "value": util.find_words_in_quote(str(e)),
                "error": str(e),
                "type": "NoValueFoundException",     
            }
        )
    

    except NoChartFoundError as e:
        return JSONResponse(
            status_code=400,
            content={
                "error": str(e),
                "type": "NoChartFoundError",
                "supported_charts": e.supported_charts
            }
        )
    
    except MissingChartException as e:
        return JSONResponse(
            status_code=400,
            content={
                "error": f"The instruction cannot be parsed. {str(e)}",
                "type": "MissingChartException"
            }
        )
    
    except ClearChartException as e:
        return JSONResponse(
            status_code=400,
            content={
                "instruction": f"Clear Chart {str(e)}",
                "type": "ClearChartException"
            }
        )
    
    
    except ValueError as e:
           raise HTTPException(
               status_code=400, 
               detail=f"The said operation cannot be performed due to: {str(e.args)}"
               )

    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Runtime Error {str(e)}"
            )
        




