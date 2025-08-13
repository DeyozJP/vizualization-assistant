# Imports
from  langgraph.graph import StateGraph, START, END 
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, AIMessage
from langgraph.graph.message import add_messages 

from langgraph.checkpoint.memory import MemorySaver 

from pydantic import BaseModel
from typing import TypedDict, List, Optional, Annotated, Literal 

import plotly.express as px 

import re 
import pandas as pd
import matplotlib.colors as mcolors 

import json, json5
import ast 

from utils import util, prompts, logger_config, plot_utils, exceptions

import logging

# Set up logger. 
graph_logger = logger_config.setup_logger("nodes", log_file="logs/node.log", level=logging.INFO)

# Define a State from TypedDict 
class VizState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    decision: Literal[0, 1]
    parsed_instruction: dict 
    updated_parsed_instruction: dict 
    visualization_code: Optional[str] 
    dataframe_filepath: Optional[str]
    general_chat_messages: Annotated[List[BaseMessage], add_messages]
    


# Define a schema for the decision 
class DecisionModel(BaseModel):
    decision: Literal[0, 1]


# Load llm 
llm = util.get_openai_llm()

# Create llm with structured llm
llm_with_strucured_output = llm.with_structured_output(DecisionModel)


# Global variable to hold the loaded dataframe
DATAFRAME_STORE = {}

# -------------------------Define all the nodes for the StateGraph----------------------------- 

# create a fuction to load the csv 
def load_csv(state: VizState, filepath):
    if not filepath:
        return {
            "messages": [AIMessage(content="No file found. Please upload the csv file")]
        }
        
    df = pd.read_csv(filepath)
    DATAFRAME_STORE['df'] = df

    return {
        "dataframe_filepath": filepath,
        # "thread_id": state.get("thread_id")
    }


# Function to generate decision.
def make_route_decision(state: VizState):
    """ This functions decides, based on the user query, whether to return 0 or 1. 
    
    args:
        -state (VizState): TypedDict object that stores the predefined data types from the graph.
    
    returns:
        -dict: to hold a key called decision which will have value either 0 or 1
    """

    user_query = state["messages"][-1].content
    if user_query:
        graph_logger.info(f"User has asked to: \n{user_query}")

    messages = state['messages']
    decision_prompt = prompts.get_decision_prompts(messages, user_query)

    try:
        decision = llm_with_strucured_output.invoke(decision_prompt).decision
        graph_logger.info(f"Decision prompt is invoked and {decision} is made.")
        return {
            "decision": decision,
            }
        
    except Exception as e:
        graph_logger.error("The Error has occured while invoking the decision_prompt.")
        raise ValueError(f"Error occured, {str(e)}")

    
# Fuction for conditional routing
def route_viz_or_chat(state: VizState) -> str:
    """
    Decide the next step based on the user's intent.

    Returns:
        - "general_chat" if the decision is 0 (general query)
        - "load_csv" if the decision is 1 (data visualization query)
    """

    decision = state['decision']

    return "general_chat" if decision == 0 else "load_csv"


# Function for general chat model
def general_chat(state: VizState) -> dict:
    """
    Handles general (non-visualization) user queries by generating a polite, concise response.

    Args:
        state (VizState): The current state of the conversation including user messages.

    Returns:
        dict: A dictionary containing the AI's response under the key 'chat_response'.
    """

    user_query = state["general_chat_messages"][-1].content
    general_chat_prompt = prompts.get_general_chat_prompt(user_query, state["general_chat_messages"], state['messages'])

    if not general_chat_prompt:
        raise ValueError("Generated general chat prompt is empty.")

    try:
        ai_response = llm.invoke(general_chat_prompt).content
        if ai_response != "":
            graph_logger.info(f"AI replied: \n{ai_response}")
        return {
            # "messages": [ai_response],
            "general_chat_messages": [ai_response ]
        }
    
    except Exception as e:
        graph_logger.error(f"Some error occurred while invoking general user query.")
        raise ValueError(f"Error Occured, {str(e)} ")


# Function to parse the user query for the visualization instructions.
def parse_instruction(state: VizState) -> dict:
    """
    Parses the user's query to extract or update visualization instructions.

    Args:
        state (VizState): A typed dictionary holding graph state, including messages and previous instructions.

    Returns:
        dict: Contains 'parsed_instruction' from the current query and 'updated_parsed_instruction' merged with previous state.
    """

    user_query = state["messages"][-1].content
    last_instruction = state.get("updated_parsed_instruction", {})

    if not state.get('dataframe_filepath'):
        graph_logger.warning("No file uploaded.")
        raise exceptions.NoFileFoundException("You have not uploaded the file.")

    df = DATAFRAME_STORE['df'] 
    df_columns = df.columns.to_list() 
    color_list = list(mcolors.CSS4_COLORS.keys())

    query_to_instruction_prompts = prompts.get_convert_query_to_instruction_prompt(
        last_instruction,
        df_columns,
        color_list,
        user_query
    )

    if not query_to_instruction_prompts:
        raise ValueError(f"Generated Query to instruction prompt is empty")
    
    try:
        # Call LLM with the prompt
        response = llm.invoke(query_to_instruction_prompts)
        graph_logger.info(f"LLM raw response: \n{response.content}")

        # Remove the markdown code blocks (```json```) and strip whitespace
        clean_content = re.sub(r"```(?:json)?|```", "", response.content).strip()
        graph_logger.info(f"LLM clean content: \n{clean_content}")
        
        # Convert the json string into the python dictionary
        parsed_dict = json5.loads(clean_content)
        graph_logger.info(f"Parsed Dictionary: \n{parsed_dict}")

        # Merge the parsed dictionary with the last instruction
        updated_instruction = util.merge_instruction(last_instruction, parsed_dict)
        graph_logger.info(f"Final Updated Instruction: \n{updated_instruction}")

        return {
            "parsed_instruction": parsed_dict,
            "updated_parsed_instruction": updated_instruction,
            # "thread_id": state.get("thread_id")
        }

    except json.JSONDecodeError as je:
        graph_logger.error("Error occured while decoding json string to update the parsed instruction")
        
        try:
            parsed_dict = ast.literal_eval(clean_content)
            updated_instruction = util.merge_instruction(last_instruction, parsed_dict)
            return {
                "parsed_instruction": parsed_dict,
                "updated_parsed_instruction": updated_instruction
            }
        except Exception as fallback_error:
            raise ValueError(f"Fallback parsing also failed: {str(fallback_error)}")
    
    except Exception as e:
        graph_logger.error(f"Some error occured, {str(e)}")
        raise RuntimeError(f"Some error occured, {str(e)} ")




# Define a function to match columns
def match_columns(state: VizState):
    df = DATAFRAME_STORE["df"]
    parsed_instruction = state['parsed_instruction']
    updated_parsed_instruction = state['updated_parsed_instruction']
    df_columns = df.columns.to_list()

    update_parse_instruction_prompt = prompts.get_prompt_to_update_instruction(
        updated_parsed_instruction,
        df_columns, 
        parsed_instruction
        )
    
    if not update_parse_instruction_prompt:
        raise ValueError("Parse instruction update not found")

    try:
        response = llm.invoke(update_parse_instruction_prompt).content

        # Ensure the response is a valid JSON 
        updated_instruction = json5.loads(response)
        if not updated_instruction:
            graph_logger.warning("No updated instruction found")

        graph_logger.info(f"Updated parsed instruction: \n{updated_instruction}")
        return {
            "updated_parsed_instruction": updated_instruction,
            # "thread_id": state.get("thread_id")
            }

    except json.JSONDecodeError:
        graph_logger.error("Error occured while updating parsed instruction in matching column node.")
        raise ValueError("LLM response is not valid json: \n {response}")
    

# Define a function to return a message for the latest visualization instruction
def visualization_chat_message(state: VizState):

    updated_parsed_instruction = state['updated_parsed_instruction']
    # latest_instruction = state['parsed_instruction']
    latest_user_query = state["messages"][-1].content
    visualization_message_prompt = prompts.get_visualization_chat_message_prompt(updated_parsed_instruction, latest_user_query)

    if not visualization_message_prompt:
        raise ValueError("Parse instruction update not found")

    try:
        response = llm.invoke(visualization_message_prompt).content
        print(f"Response:\n\n {response}")
        if response:
            graph_logger.info(f"Ai response: \n {response}")
        elif response == "":
            graph_logger.error("Cannot intrepret the latest updated instruction for messages.")
            raise ValueError("Cannot interpret the latest updated instruction for messages")
        return {
            "messages": [AIMessage(content=response)]
        }

    except Exception as e:
        graph_logger.error("Error occured while updating visualization message.")
        raise ValueError("LLM failed to generate a valid response for visualization message. Error: {str)e)}")

   
# Define a function for visualization code and data:
def get_visualization_code_data(state: VizState):
    dataframe  = DATAFRAME_STORE['df']
    updated_instruction = state['updated_parsed_instruction'] 
    


    # Extract the information returned by previous steps
    chart_type = updated_instruction.get("chart", None)
    x = updated_instruction.get("x", None)
    y = updated_instruction.get("y", None)
    agg_function = updated_instruction.get("agg", None)
    color = updated_instruction.get("color", None)
    filters = updated_instruction.get("filters", None)
    title = updated_instruction.get("title", None)
    text_auto = updated_instruction.get("text_auto", False)
    color_discrete_map = updated_instruction.get("color_discrete_map", None)
    color_discrete_sequence = updated_instruction.get("color_discrete_sequence", None)
    yaxis = updated_instruction.get("yaxis", None)
    xaxis = updated_instruction.get("xaxis", None)
    orientation = updated_instruction.get("orientation", None)
    font = updated_instruction.get("font", None)
    legend = updated_instruction.get("legend", None)
    xaxis_title = updated_instruction.get("xaxis_title", None)
    yaxis_title = updated_instruction.get("yaxis_title", None)
    width = updated_instruction.get("width", None)
    height = updated_instruction.get("height", None)
    names = updated_instruction.get("names", None)
    bins = updated_instruction.get("nbins", None)
    values = updated_instruction.get("values", None)
    remarks = updated_instruction.get("remarks", None)

    if remarks:
        graph_logger.info(f"Instructed to do : {remarks}")
        raise exceptions.ClearChartException("Instructed to clear the chart")

    if not chart_type:
        graph_logger.error("Missing chart type in instruction.")
        raise exceptions.MissingChartException("Missing chart type in instruction.")
    
    # validate if the columns in instruction are in the dataset 
    requested_columns = [x, y, color, values]

    if filters:
        requested_columns.extend(key for key in filters.keys())
    
    try:
        util.validate_columns(dataframe, requested_columns)
    except exceptions.NoColumnFoundException as e:
        graph_logger.error(f"Column requested not found in the dataframe, {str(e)}")
        raise exceptions.NoColumnFoundException(
            f"Columns requested not found: {str(e)}. ",
            list(dataframe.columns)
        )

    if not x and not y and not names:
        graph_logger.error("Either 'x' or 'y', and 'names' must be required for the plotting.")
        raise ValueError("Either 'x' or 'y', and 'names' must be required for the plotting.")
    
    filter_df = dataframe 

    # Filter the dataframe if filters in in the instruction 
    if filters:
        try:
            filter_df = plot_utils.filter_dataframe(filter_df, filters)
            graph_logger.info(f"Filtered df: \n\n {filter_df.head(5)}")

        except exceptions.NoColumnFoundException as e:
            graph_logger.error(f"Error Occured while filtering dataframe, {str(e)}")
            raise 
        
        except exceptions.NoValueFoundException as e:
            graph_logger.error(f"Error Occured while filtering dataframe, {str(e)}")
            raise 

        except Exception as e:
            graph_logger.error("Error occured while filtering the dataframe}")
            raise ValueError(f"Error occured while filtering the dataframe, {str(e)}")


    # ----------------------------Main Plotting Logic----------------------------------
    supported_charts = plot_utils.SUPPORTED_CHARTS

    if chart_type.lower() not in supported_charts:
        graph_logger.error("Unsupported chart type in instructions.")
        raise exceptions.NoChartFoundError(
            f"Unsuported chart type: {chart_type}",
            list(supported_charts.keys())
            )
    
    chart_func = supported_charts[chart_type.lower()]

    # As piechart needs different arguments, so exclude them here. 

    if chart_type not in [ "pie", "doughnut"]: # later add other chart type such as map as these charts have diffrent implementation method than the common charts.

        # Incase of barchart, it can be simple barchart, grouped barchart or stacked barchart
        # But the plotting method is same but using barmode

        barmode = None # for simple barchart 
        if chart_type.lower().startswith("stack") or chart_type.lower().startswith("group"):
            barmode = "stack" if chart_type.lower().startswith("stack") else "group"
            chart_type = "bar"


        # #------------------------NO AGGREGATION--------------------------------

        if not agg_function:
            plot_kwargs = {
                "x": x if x else None,
                "y": y if y else None
            }

            if orientation == "h":
                plot_kwargs["x"] = y
                plot_kwargs["y"] = x

            # Update the plot main arguments
        
            updated_plot_kwargs = plot_utils.update_plot_kwargs(
                filter_df,
                plot_kwargs,
                color=color,
                title=title,
                text_auto=text_auto,
                color_discrete_sequence=color_discrete_sequence,
                color_discrete_map=color_discrete_map,
                # color_continous_scale=color_continuous_scale,
                orientation=orientation  
            )
            # Update the plot arguments is user passes nbins, which is only applicable to histogram.
            if bins is not None and chart_type == "histogram":
                updated_plot_kwargs['nbins'] = bins

            non_aggregated_figure = chart_func(filter_df, **updated_plot_kwargs)
        

            # Update the plot layout arguments 
            updated_figure = plot_utils.update_layout(non_aggregated_figure,
                                                    legend=legend,
                                                    title=title,
                                                    font=font,
                                                    yaxis=yaxis,
                                                    xaxis=xaxis,
                                                    xaxis_title=xaxis_title,
                                                    yaxis_title=yaxis_title,
                                                    barmode=barmode,
                                                    width=width,
                                                    height=height,
                                                    )
            
            return {"visualization_code": updated_figure.to_json()}



        #-----------------------------AGGREGATION-----------------------------------------------
        
        group_cols = [col for col in [x, color] if col]

        
        if agg_function == "count":
            df_grouped = filter_df.groupby(group_cols).size().reset_index(name="count")
            plot_kwargs = {
                "x": x,
                "y": "count", 
            }

            if orientation == "h":
                plot_kwargs["x"] = "count"
                plot_kwargs["y"] = x


        elif agg_function in ["sum", "mean", "median"]:
            if not y:
                raise ValueError(f"`{agg_function}' requires a measure 'y' column.")
            
            # Validate if the y is numeric column
            if not util.is_numeric_column(filter_df, y):
                graph_logger.error(f"Cannot aggregate the dataframe as {y} is not numeric column")
                raise ValueError(f"Cannot apply aggregation '{agg_function}' on non-numeric column '{y}'.")
                    
            plot_kwargs = {
                "x": x,
                "y": y,
                # "color": color if color else None
            }

            if orientation == "h":
                plot_kwargs["x"] = y
                plot_kwargs["y"] = x
            
            df_grouped = filter_df.groupby(group_cols)[y].agg(agg_function).reset_index()
            

        else:
            graph_logger.error(f"{agg_function} is not supported.")
            raise ValueError("Unsupported aggregation function: `{agg_function}`.")
        
        updated_plot_kwargs = plot_utils.update_plot_kwargs(df_grouped,
                                                            plot_kwargs,
                                                            color=color,
                                                            title=title,
                                                            text_auto=text_auto, 
                                                            color_discrete_sequence=color_discrete_sequence,
                                                            color_discrete_map=color_discrete_map,
                                                            orientation=orientation)
        
        aggregated_figure = chart_func(df_grouped, **updated_plot_kwargs)

        updated_aggregated_figure = plot_utils.update_layout(aggregated_figure,
                                                            legend=legend,
                                                            font=font,
                                                            yaxis=yaxis,
                                                            xaxis=xaxis,
                                                            yaxis_title=yaxis_title,
                                                            xaxis_title=xaxis_title, 
                                                            height=height,
                                                            width=width,
                                                            title=title,
                                                            barmode=barmode)
        
        return {
            "visualization_code": updated_aggregated_figure.to_json(),
            # "thread_id": state.get("thread_id")
            }
    
    elif chart_type in ["pie", "doughnut"]:
        
        # Aggregate data 
        group_cols = [col for col in [names, color] if col]
    
        if not group_cols:
            raise ValueError("Pie/Doughnut charts require at least 'names' or 'color' for grouping.")

        if not agg_function or agg_function == "count":
            agg_df = filter_df.groupby(group_cols).size().reset_index(name="count")
            value_col = "count"

        else:
            if not values:
                raise ValueError(f"Aggregation '{agg_function}' requires a 'values' column.")
            
            if not util.is_numeric_column(filter_df, values):
                raise ValueError(f"Cannot apply aggregation '{agg_function}' on non-numeric column '{values}'.")
            
            agg_df = filter_df.groupby(group_cols)[values].agg(agg_function).reset_index(name=agg_function)
            value_col = agg_function

        # Debug log 
        graph_logger.info(f"Aggregated Dataframe for {chart_type}: \n{agg_df}")

        plot_kwargs = {
                "names":str(names),
                "values":str(value_col)
            }
        
        if chart_type == "doughnut":
            plot_kwargs['hole'] = 0.4

            
        updated_plot_kwargs = plot_utils.update_plot_kwargs(agg_df,
                                                            plot_kwargs,
                                                            color=color,
                                                            title=title,
                                                            text_auto=text_auto,
                                                            color_discrete_map=color_discrete_map,
                                                            color_discrete_sequence=color_discrete_sequence,
                                                            )
        
        graph_logger.info(f"Plot kwargs for {chart_type}: {updated_plot_kwargs}")
        graph_logger.info(f"agg_df columns: {agg_df.columns.tolist()}")


        try:
            pie_chart = px.pie(
                agg_df, 
                **updated_plot_kwargs
            )
        except Exception as e:
            graph_logger.error(f"Error while creating {chart_type}: {str(e)}")
            raise

        try:

            updated_pie_chart = plot_utils.update_layout(
                pie_chart,
                legend=legend,
                xaxis_title=xaxis_title,
                yaxis_title=yaxis_title,
                width=width, 
                height=height
            )
        except Exception as e:
            graph_logger.error(f"Error while updating pie chart layout: {e}")
            raise
        
        graph_logger.info("Returning pie chart JSON.")
        return {
            "visualization_code":updated_pie_chart.to_json(),
            # "thread_id": state.get("thread_id")
            }


    


