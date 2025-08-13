
import pandas as pd  
import os 
from dotenv import load_dotenv 
from langchain_openai import ChatOpenAI
import re
from utils import exceptions



def get_api_key(key="open_ai"):
    """
    Get the API key from environment variables.

    Args:
        key (str): API key identifier (default: "open_ai").

    Raises:
        ValueError: If key is unknown.
        EnvironmentError: If environment variable is missing.

    Returns:
        str: The API key.
    """

    load_dotenv()

    map_key = {
        "open_ai" : "OPENAI_API_KEY"
    }
    
    if key not in map_key:
        raise ValueError(f"Unknown api key name '{key}'.")

    api_key = os.getenv(map_key[key])

    if not api_key:
        raise EnvironmentError(f"Environment variable '{map_key[key]}' not found or is empty.")

    return api_key 



def get_openai_llm(model="gpt-4o-mini"):
    """
    Initialize and return an OpenAI LLM instance.

    Args:
        model (str): Model name to load (default: "gpt-4o-mini").

    Raises:
        ValueError: If initialization fails.

    Returns:
        ChatOpenAI: The LLM instance.
    """

    try:
        llm = ChatOpenAI(model=model, temperature=0.1, api_key=get_api_key())
        return llm
    except Exception as e:
        raise ValueError(f"Error while loading Open AI model, {str(e)}")
        



def deep_update(original, updates):
    """
    Recursively update a dictionary with values from another dictionary.

    Args:
        original (dict): The dictionary to be updated.
        updates (dict): The dictionary with updates.

    Returns:
        dict: The updated dictionary.
    """

    for key, value in updates.items():
        if isinstance(value, dict) and key in original and isinstance(original[key], dict):
            deep_update(original[key], value) 
        else:
            original[key] = value
    return original



def normalize_color_discrete_map(dataframe, column, color_discrete_map):
    """
    Matches LLM-generated color map keys (possibly lowercase) with actual dataframe values (with true casing).
    
    Args:
        dataframe (pd.DataFrame)
        column (str): The column to match against
        user_color_map (dict): e.g., {'germany': 'blue', 'france': 'red'}
    
    Returns:
        dict: e.g., {'Germany': 'blue', 'France': 'red'}
    """
    if not column:
        return {}
    
    actual_values = dataframe[column].unique()

    # Create a map with correct capitalization.
    normalized_map  = {}

    for actual_value in actual_values:
        for key, color_value in color_discrete_map.items():
            if actual_value.lower() == key.lower():
                normalized_map[actual_value] = color_value

    return normalized_map



def is_numeric_column(df, column):
    """
    Check if a DataFrame column has a numeric dtype.

    Args:
        df (pd.DataFrame): The DataFrame.
        column (str): Column name to check.

    Returns:
        bool: True if numeric, False otherwise.
    """
    return pd.api.types.is_numeric_dtype(df[column])



def validate_aggregation(dataframe, y, agg_function):
    """
    Validate that aggregation can be applied to the given column.

    Args:
        dataframe (pd.DataFrame): The DataFrame.
        y (str): Column name for aggregation.
        agg_function (str): Aggregation function name.

    Raises:
        ValueError: If agg_function is set but y is not numeric.
    """
 

    if agg_function:
        if not is_numeric_column(dataframe, y):
            raise ValueError(
                f"Cannot apply aggregation `{agg_function}` on non-numeric column"
            )
        


def merge_instruction(old_instruction: dict, new_instruction: dict) -> dict:
    """
    Merge chart instructions, replacing or removing keys as needed.

    Args:
        old_instruction (dict): Previous chart configuration.
        new_instruction (dict): New chart configuration updates.

    Returns:
        dict: Updated chart instruction.
    """


    if not old_instruction or old_instruction.get("chart") != new_instruction.get("chart"):
        # new chart type -start fresh 
        return new_instruction
    
    # Same chart type merge incrementally
    merged = old_instruction.copy()
    merged = deep_update(merged, new_instruction)

    for key, value in new_instruction.items():
        if value is None or value == "":
            # remove this key if exist 
            if key in merged:
                del merged[key]
    
    # In case where new filters is aksed.
    if "filters" in new_instruction:
        merged['filters'] = new_instruction['filters']
    

    return merged



# def sanitize_visualization_code(code: str) -> str:
#     """
#     Clean and adjust Plotly visualization code for Streamlit execution.

#     - Converts JSON-style literals (true/false/null) to Python syntax.
#     - Detects the Plotly figure variable.
#     - Appends st.plotly_chart() call if missing.

#     Args:
#         code (str): Raw Python code containing Plotly visualization.

#     Returns:
#         str: Sanitized and executable code for Streamlit.
#     """
#     # Replace JSON-style literals
#     code = re.sub(r'\bfalse\b', 'False', code, flags=re.IGNORECASE)
#     code = re.sub(r'\btrue\b', 'True', code, flags=re.IGNORECASE)
#     code = re.sub(r'\bnull\b', 'None', code, flags=re.IGNORECASE)

#     # Match plotly express or graph objects figure assignment
#     fig_var = None

#     # Try plotly express pattern
#     match = re.search(r'(\w+)\s*=\s*px\.\w+\(.*?\)', code)
#     if match:
#         fig_var = match.group(1)
#     else:
#         # Try graph_objects
#         match = re.search(r'(\w+)\s*=\s*go\.Figure\(.*?\)', code)
#         if match:
#             fig_var = match.group(1)

#     if not fig_var:
#         raise ValueError("No Plotly figure found in the code.")

#     # Avoid duplicate rendering
#     if "st.plotly_chart" not in code:
#         unique_key = str(uuid.uuid4()).replace("-", "_")
#         code += f"\n\nimport streamlit as st\nst.plotly_chart({fig_var}, use_container_width=True, key='{unique_key}')"

#     return code


def validate_columns(df: pd.DataFrame, columns_to_check: list):
    """
    Ensure all specified columns exist in the DataFrame.

    Args:
        df (pd.DataFrame): DataFrame to check.
        columns_to_check (list): List of column names to validate.

    Raises:
        NoColumnFoundException: If one or more columns are missing.
    """

    missing = [col for col in columns_to_check if col and col not in df.columns]

    if missing:
        raise exceptions.NoColumnFoundException(
            missing,
            available_columns=list(df.columns)
        )
    
def handle_backend_response(api_response: dict) -> str:
    """
    Convert structured backend error responses into user-friendly messages.

    Args:
        api_response (dict): Backend API response containing 'type', 'error', 
                             and optional metadata.

    Returns:
        str: A descriptive message for display to the user.
    """

    if api_response.get("type") == "NoColumnFoundException":
        asked_column = api_response.get("error").split(":", 1)[-1].strip()

        available_columns = api_response.get("available_columns", [])

        return(
            
            f"Sorry, it looks like {asked_column} you requested are not in the dataset.\n\n"

            f"Here are the available columns you can use any of the following columns:\n{', '.join(available_columns)}.\n\n"
            
            f"Please try again using these columns names."
            )

    elif api_response.get("type") == "NoChartFoundError":
        chart_type = api_response.get("error").split(":", 1)[-1].strip()
        supported_charts = api_response.get("supported_charts", [])
        
        return f"""
        Unfortunately, i cannot creat a {chart_type} chart at the momoment. \n\n
        I can only create these charts: \n
        {", ".join(supported_charts)} 
        """
    
    
    elif api_response.get("type") == "MissingChartException":
        # error = api_response.get("error").split(":")[1].strip()
        return f"""
        "I couldn't understand your request — it looks like you didn’t specify the type of chart you want. 
        Please try again and clearly mention the chart type (e.g., ‘Create a bar chart of sales by month’ or 
        ‘Show a scatter plot of height vs. weight’)."
        """
        
    elif api_response.get("type") == "ClearChartException":
        # error = api_response.get("error").split(":")[1].strip()
        return f"""
        Sure, I have cleared previous chart!.
        """
    
    elif api_response.get("type") == "NoValueFoundException":
        incorrect_value = api_response.get("value")
        return f"""
            Oops! It seems '{incorrect_value}' isn't present in the dataset. Could you please try a different filter value?
            """
    # elif api_response.get("error"):
    #     # General Error fallback
    #     return f"Oops! an error occured: {api_response.get('error')}"
    # else:
    #     return api_response.get("response", "Chart created successfully.")



# Parse range handling 
def handle_range(lower=None, upper=None):
    """
    Return the given lower and upper range values as a tuple.

    Args:
        lower: Optional lower bound.
        upper: Optional upper bound.

    Returns:
        tuple: (lower, upper)
    """
    return lower, upper

def parse_range_value(range_value):
    """
    Parse a range value from a string or list into numeric bounds.

    Args:
        range_value (str | list): Range expressed as text (e.g., "10 to 20", "> 5")
            or a two-element list of bounds.

    Returns:
        tuple: (lower, upper) numeric bounds, or (None, None) if not found.
    """

    if isinstance(range_value, str):
        val = range_value.lower().strip()

        # Check "between" first
        match_between  = re.search(r"(\d+(?:\.\d+)?)\s*(?:and|to)\s*(\d+(?:\.\d+)?)", val)
        if match_between:
            lower = float(match_between.group(1))
            upper = float(match_between.group(2))
            return handle_range(lower, upper)
        
        # Extract number (for other cases)
        match = re.search(r"(\d+(?:\.\d+)?)", val)
        number = float(match.group(1)) if match else None 

        if number is None:
            raise ValueError(f"Could not parse numeric value from {range_value}")

        # Check greater or equal before just greater
        if any(kw in val for kw in [">=", "above", "over", "more than", "greater than", ">"]):
            return handle_range(number, None)

        if any(kw in val for kw in ["<=", "below", "under", "less than", "smaller than", "<"]):
            return handle_range(None, number)

        # If no keywords, treat as exact match
        return number, number

    elif isinstance(range_value, list) and len(range_value) == 2:
        return handle_range(range_value[0], range_value[1])

    return None, None


def find_words_in_quote(text):
    """
    Extract the first substring found within single quotes.

    Args:
        text (str): Input text to search.

    Returns:
        str | None: Captured text inside single quotes, or None if not found.
    """
    match = re.search(r"'([^']*)'", text)
    if match:
        captured = match.group(1)
        return captured