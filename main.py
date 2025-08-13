import sys 
from langchain_core.messages import HumanMessage, AIMessage
from graphs import workflow
import plotly.io as pio
from utils.exceptions import NoFileFoundException
import os


# if len(sys.argv) < 2:
#     print("Usage: python <filename> <filepath>")
#     sys.exit(1)

filepath = sys.argv[1] if len(sys.argv) > 1 else None 


# Setup thread_id and initial state
thread_id = "1"
initial_state = {
    "messages": [],
    "general_chat_messages": []
    # "thread_id": thread_id
}

while True:
    user_instruction = input("type here..............")
    print(f"User Instruction: {user_instruction}")

    if user_instruction.lower() in ["exit", "bye", "quit"]:
        sys.exit(1)

    #------------------Upload files during chat via terminal--------------------------
    if user_instruction.startswith("upload"):
        path = user_instruction[len("upload"):].strip()
        if os.path.exists(path) and path.endswith(".csv"):
            filepath = path
            print(f"File uploaded and set: {filepath}")
        else:
            print("Invalid file path or file is not a CSV.")
        continue 

    # Append the user instruction 
    initial_state['messages'].append(HumanMessage(content=user_instruction))
    initial_state['general_chat_messages'].append(HumanMessage(content=user_instruction))
    config = {"configurable": {"thread_id": thread_id}}

    # Invoke the message by workflow 
    try:
        response = workflow.workflow(filepath=filepath).invoke(initial_state, config=config)
        initial_state.update(response)

        if response['decision'] == 0:
            print(f"AI: {initial_state['general_chat_messages'][-1].content}")
      

        else:
            # print("AI reposne:", response.get("updated_parsed_instruction"))
            visualization_message = initial_state['messages'][-1].content
            print(f"AI Messsage: {visualization_message}")
            fig = pio.from_json(initial_state['visualization_code'])
            fig.show()

    except NoFileFoundException as e:
         print(f"AI Message: {str(e)}")
         initial_state['messages'].append(AIMessage(content=str(e)))

    except ValueError as e:
            print(f"The said operation cannot be performed due to: {str(e.args)}")

    except Exception as e:
        print(f"Some other error has occured, {e}")
    

    
