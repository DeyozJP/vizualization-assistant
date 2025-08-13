from langgraph.graph import StateGraph, START, END 
from langgraph.checkpoint.memory import MemorySaver

from functools import partial
from graphs import nodes 






#----------------------Setup the feature to enter argumemt from terminal-----------------------------




# ----------------------------------Nodes and for the workflow---------------------------------------
def workflow(filepath):
# Initialize the workflow 
    workflow = StateGraph(nodes.VizState)

    # Add all the nodes 
    workflow.add_node("make_route_decision", nodes.make_route_decision)
    workflow.add_node("general_chat", nodes.general_chat)

    custom_load_csv = partial(nodes.load_csv, filepath=filepath)
    workflow.add_node("load_csv", custom_load_csv)

    workflow.add_node("parse_instruction", nodes.parse_instruction)
    workflow.add_node("update_instruction", nodes.match_columns)
    workflow.add_node("visualization_message", nodes.visualization_chat_message)
    workflow.add_node("get_visualization_data_and_codes", nodes.get_visualization_code_data)


    # Add edges to the nodes 
    workflow.add_edge(START, "make_route_decision")
    workflow.add_conditional_edges(
        "make_route_decision",
        nodes.route_viz_or_chat,
        {
            "load_csv": "load_csv",
            "general_chat": "general_chat"
        }
        )
    workflow.add_edge("load_csv", "parse_instruction")
    workflow.add_edge("parse_instruction", "update_instruction")
    workflow.add_edge("update_instruction", "visualization_message")
    workflow.add_edge("update_instruction", "get_visualization_data_and_codes")
    workflow.add_edge(["get_visualization_data_and_codes", "visualization_message"], END)
    workflow.add_edge("general_chat", END)

    # Initialize the memorysaver 
    checkpoint = MemorySaver()

    # Compile the workflow 
    compiled_workflow = workflow.compile(checkpointer=checkpoint)

    return compiled_workflow 
