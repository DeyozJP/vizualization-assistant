
import plotly.express as px
import pandas as pd
import re
from datetime import datetime
from utils import util, exceptions

SUPPORTED_CHARTS = {
    "bar": px.bar,
    "scatter": px.scatter,
    "line": px.line,
    "box": px.box,
    "histogram": px.histogram,
    "pie": px.pie,
    "doughnut": px.pie,
    "area": px.area,
    "violin": px.violin,
    "funnel": px.funnel,
    "grouped bar": px.bar,
    "stacked bar": px.bar    
}

def update_plot_kwargs(
        df, 
        plot_kwargs,
        color=None, 
        title=None,
        text_auto=None,
        color_discrete_sequence=None,
        color_discrete_map=None,
        # color_continuous_scale=None,
        orientation=None,
        ):
    
    """
    Update Plotly chart keyword arguments based on provided parameters.

    Args:
        df (pd.DataFrame): Data source.
        plot_kwargs (dict): Existing Plotly keyword arguments to update.
        color (str, optional): Column name for color grouping.
        title (str, optional): Chart title.
        text_auto (bool | str, optional): Auto text formatting for bars.
        color_discrete_sequence (list, optional): List of discrete colors.
        color_discrete_map (dict, optional): Mapping of values to colors.
        orientation (str, optional): Chart orientation ('h' or 'v').

    Returns:
        dict: Updated Plotly keyword arguments.
    """

    if color:
        plot_kwargs['color'] = color

    if title:
        plot_kwargs['title'] = title

    if text_auto:
        plot_kwargs['text_auto'] = text_auto

    if color_discrete_sequence:
          plot_kwargs['color_discrete_sequence'] = color_discrete_sequence 

    if color_discrete_map:
        normalized = util.normalize_color_discrete_map(df, color, color_discrete_map)
        if not normalized:
            print(f"Warning: No matching color values found in column {color} ")
        plot_kwargs['color_discrete_map'] = normalized

    # if color_continuous_scale:
    #     plot_kwargs['color_continuous_scale'] = color_continuous_scale

    # if orientation:
    #     plot_kwargs['orientation'] = orientation

    return plot_kwargs
    
    
def update_layout(
        figure,
       
        # yaxis=None,
        # xaxis=None,
        legend=None,
        font=None,
        xaxis_title=None,
        yaxis_title=None,
        yaxis=None,
        xaxis=None, 
        width=None, 
        height=None,
        barmode=None,
        title=None):
        """
    Update Plotly figure layout with provided styling options.

    Args:
        figure (plotly.graph_objs._figure.Figure): Plotly figure to update.
        legend (bool, optional): Show/hide legend.
        font (dict or str, optional): Font settings for title.
        xaxis_title (str or bool, optional): Title for x-axis or False to hide.
        yaxis_title (str or bool, optional): Title for y-axis or False to hide.
        yaxis (bool, optional): Show/hide y-axis.
        xaxis (bool, optional): Show/hide x-axis.
        width (int, optional): Figure width.
        height (int, optional): Figure height.
        barmode (str, optional): Bar mode ('group', 'stack', etc.).
        title (str, optional): Chart title text.

    Returns:
        plotly.graph_objs._figure.Figure: Updated figure.
    """

        if yaxis is not None:
            figure.update_layout(yaxis={"visible": yaxis})

        if xaxis is not None:
            figure.update_layout(xaxis={"visible": xaxis})

        if legend is not None:
            figure.update_layout(showlegend=legend)
       
      
        if font and isinstance(font, dict):
            figure.update_layout(title=
                                {
                                    "text": title,
                                    "font": font
                                })
        if font and isinstance(font, str):
            figure.update_layout(title=dict(font={"font": font}))

        if xaxis_title == False:
            figure.update_layout(xaxis_title="")
        # else:
        #     figure.update_layout(xaxis_title=figure.layout.xaxis.title.text)

        if yaxis_title == False:
            figure.update_layout(yaxis_title="")
        # else:
        #     figure.update_layout(yaxis_title=figure.layout.yaxis.title.text)
            
        if barmode:
            figure.update_layout(barmode=barmode)

        if width:
            figure.update_layout(width=width)

        if height:
            figure.update_layout(height=height)

        return figure

    
    

    # if not x and not y:
    #     raise ValueError("Either 'x', or 'y', must be specified for plotting")
    
    

    # if xaxis_title:
    #     plot_kwargs['labels'] = {figure.layout.xaxis.title.text: xaxis_title}

    # if yaxis_title:
    #     plot_kwargs['labels'] = {figure.layout.yaxis.title.text: xaxis_title}

# Function to filte the dataframe 
def filter_dataframe(dataframe: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """
    Filter a DataFrame based on provided criteria.

    Args:
        dataframe (pd.DataFrame): Input DataFrame to filter.
        filters (dict): Dictionary specifying filters for columns. 
            Values can be:
            - str: exact string match (case-insensitive).
            - list of str: multiple string matches (case-insensitive).
            - dict: range or comparison filters like 'range', 'between', 'gt', 'gte', 'lt', 'lte'.

    Returns:
        pd.DataFrame: Filtered DataFrame.

    Raises:
        NoColumnFoundException: If a filter column is not in the DataFrame.
        NoValueFoundException: If a string filter value is not present in the column.
    """
    

    # Check if filters is not none and it is of dictionary type
    if filters is None or not isinstance(filters, dict):
        return dataframe
    
    filter_df = dataframe.copy()
    

    for key, value in filters.items():
        # Check is the key in the filters is a valid column name 
        if key not in dataframe.columns:
            raise exceptions.NoColumnFoundException(f"The column name {key} is not in the dataframe.")
        
        col_data = filter_df[key]

        # Normalize string columns once for filtering if dtype is object/string
        if pd.api.types.is_string_dtype(col_data):
            col_str = col_data.str.strip().str.lower()
        else:
            col_str = col_data


        # Check if the value is string 
        if isinstance(value, str):
            if not pd.api.types.is_string_dtype(col_data):
                raise ValueError(f"Filter value is a string but column '{key}' is not string dtype.")
    
            # Added line to check if the filtered value is in the column.
            if value.strip().lower() not in list(col_str.unique()):
                raise exceptions.NoValueFoundException(f"The value '{value}' is not in the dataset.")
            
            filter_df =  filter_df[col_str==value.strip().lower()]
            continue
        
        # Check if the valiue is list 
        if isinstance(value, list):
            if not pd.api.types.is_string_dtype(col_data):
                raise ValueError(f"Filter value is a list of strings but column '{key}' is not string dtype.")
            unique_vals = list(col_str.unique())
            for v in value:
                if v.strip().lower() not in unique_vals:
                    raise exceptions.NoValueFoundException(f"The value '{v}' is not in the dataset.")

            filter_df = filter_df[col_str.isin([v.strip().lower() for v in value])]
            continue
            
    
        # Check if the value is dictionary 
        if isinstance(value, dict):
            if "range" in value:
                range_value = value['range']
                
               
                if "year" in range_value:  # if years in query 
                    match = re.search(r"(last|past|previous|recent)[_\s]*(\d+)[_\s]*(years)", range_value, re.IGNORECASE)
                    if match:
                        n_years = int(match.group(2))
                        current_year = datetime.now().year
                        years = range(current_year - n_years + 1, current_year + 1)
                        filter_df = filter_df[col_data.isin(years)]
            
                else: # General numeric range filter
                    lower, upper = util.parse_range_value(range_value)
                
                    if lower is not None and upper is not None:
                        filter_df = filter_df[col_data.between(lower, upper)]
                    elif lower is not None:
                        filter_df = filter_df[col_data >= lower]
                    elif upper is not None:
                        filter_df = filter_df[col_data <= upper]

            elif "between" in value:
                start, end  = value["between"]
                filter_df = filter_df[col_data.between(start, end)]

            elif "gt" in value:
                filter_df = filter_df[col_data > value["gt"]]

            elif "gte" in value:
                filter_df = filter_df[col_data >= value["gte"]]

            elif "lt" in value:
                filter_df = filter_df[col_data < value['lt']]

            elif "lte" in value:
                filter_df = filter_df[col_data <= value["lte"]]

    return filter_df
                    




