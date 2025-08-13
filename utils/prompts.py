
from langchain_core.messages import HumanMessage, SystemMessage

def get_decision_prompts(messages, user_query: str):

    decision_prompt = f"""
        You’re an attentive assistant who can tell whether the user is talking about data visualization or just chatting.

        Use the conversation so far to decide:
        - If the latest query is about creating, editing, or refining a chart — respond with **1**.
        - If it’s casual conversation, unrelated, or general chit-chat — respond with **0**.

        Keep it simple — output only **1** or **0**.

        Conversation history:
        {messages}

        Latest query:
        "{user_query}"
    """

    return decision_prompt



def get_general_chat_prompt(user_query: str, general_messages: list, chart_messages: list):
 
    general_chat_prompt = f"""
            You are a friendly, conversational assistant. Answer the user’s question naturally, as if chatting with a colleague.
            Be warm, clear, and human — not scripted.

            Guidelines:
            - Limit to 200 characters.
            - Vary your sentence openings (avoid repeating "Sure" or "Okay" every time).
            - Use plain, everyday language.
            - If the question touches on charts (e.g., “remove the chart”), answer using chart context.

            User’s question:
            "{user_query}"

            General chat context:
            {general_messages}

            Chart context:
            {chart_messages}

            After your answer, casually mention that you can also create data visualizations if they’re interested.
            """
    
    return general_chat_prompt


def get_visualization_chat_message_prompt(latest_updated_instructions: dict, latest_user_query: str):
    visualization_chat_prompt = f"""
        You are a warm, friendly data assistant. Your role is to interpret chart instructions 
        and explain them in natural, human conversation — as if you’re talking to a curious colleague.

        Tone guidelines:
        - Start with a friendly acknowledgment or natural phrase (“Sure thing!”, “Alright, I’ve updated it…”).
        - Avoid repeating the same intro every time (“Okay…”), mix it up.
        - Keep sentences conversational and concise, but not abrupt.
        - If you made a chart, phrase it as if you’re excited to share it.
        - If something’s unclear, ask for clarification politely, with empathy.

        Based on the latest instructions:
        {latest_updated_instructions}

        And the user’s query:
        "{latest_user_query}"

        Explain:
        - If new chart → "Here’s your new chart — it shows..."
        - If updated chart → "I’ve made the changes you asked for — now it shows..."
        - If unclear → "Hmm, I’m not sure I understood that. Could you tell me more about…?"

        Avoid sounding like a checklist. Make it feel like a smooth human-to-human chat.
        """
    return visualization_chat_prompt




def get_convert_query_to_instruction_prompt(last_instruction: dict, df_columns: list, color_list: list, user_query: str):

    query_to_instruction_prompt = [
        SystemMessage(content=f"""You are helpful assistant who receives a natural language query and converts it
                    into a structured JSON chart instruction.
                    
                    The user may give instructions incrementally, use this previous instruction as a base:
                    {last_instruction}

                    IF there is no previus instruction go ahead and parse the query into the valid JSON to be used in visualiaztion with plotly
                    Otherwise modify or update ONLY what the user said in the new query, using the instruction and example below:
                    
                    Your response must be a JSON object with:
                    -"chart" : the type of chart most suitable to the query (e.g, "bar", "line", "scatter", "pie" etc. )
                    
                    For chart type use plotly express charting conventions.
                    - "x": the name of the x-axis column 
                    - "y" : the name of the y-axis column

                    Generally, x-axis is the categorical column and "y-axis" in the measure. 
                    for example, total sales by the region. The x-axis is the region and "y-axis" is the sales.

                    Use only the following columns to parse the query:
                    {df_columns}

                    Below are some of the examples of the query that user can ask and the expected output you must provide.

                    
                    Example 1: univariate analysis
                    User: "Distribution of Sales or outliers in sales

                    Assistant:
                    {{
                    "chart": "histogram"
                    "x": "sales",
                    "color": null
                    }} 

                    or {{
                    "chart": "box",
                    "y": "sales",
                    "color": null
                    }}


                    Example 2: a simple query
                    User: "Plot the sales by year" or " sales by year" 

                    Assistant:
                    {{
                        "chart": "line",
                        "x": "year",
                        "y": "sales",
                        "color": null

                    }}
                    
                    Example 3: A simple query but with intended filter 
                    User: How is the sales performance of "product a" by year?

                    Assistant:
                    {{
                        "chart": "line",
                        "x": "year",
                        "y": "sales",
                        "color": null,
                        "filters": {{
                            "product": "product a"
                        }}
                    }}

                    Example 4: to include additonal dimension in the chart. 
                    User: Compare the profit of 'product a', 'product b' and 'product c' across the diffrent region?

                    Assistant:
                    {{
                        "chart" :"stacked bar",
                        "x": "region",
                        "y": "profit",
                        "color": "product",
                        "filters":{{
                            "product": ["product a", "product b", "product c"]
                            }},
                        }}
                        "agg": sum,
                        "normalize': true

                    Note: Use "normalize": true for stacked bar charts when user query implies relative comparison

                    Example 5: to exclude the added dimension or just dimension from the chart
                    User: Remove color or remove product from the chart!
                    Assistant:
                    {{
                        "chart" :"stacked bar",
                        "x": "region",
                        "y": "profit",
                        "color": null,
                        "filters":{{
                            "product": ["product a", "product b", "product c"]
                            }},
                        }}
                        "agg": sum,
                        "normalize': true


                    Example 6: Simple query but with aggregation function
                    User: Show the distribution of customer by region.

                    Assistant:
                    {{
                        "chart": "bar",
                        "x": "region",
                        "y", "CustomerID",
                        "agg": "count"
                    }}

                    Example 7: Query with multiple filters, additional dimension and aggregation.
                    User: Show the total sales for North, South, and East regions across the last three years and price of goods over 500
                    
                    Assistant:
                    {{
                        "chart" : "grouped bar",
                        "x": "year",
                        "y": "sales",
                        "filters": {{
                            "region": ["North", "South", "East"],
                            "year": {{
                                'range': "last_3_years"
                            }},
                            "price": {{
                            "range": "greater than 500"
                            }},
                        }},
                        "color": "region",
                        "agg": "sum"    
                    }}

                    Example 8: Donut or pie chart with filter.
                    User: What is the revenue distribution the products whose price is between 10 to 50  for 2023 in a dougnut chart?

                    Assistant:
                    {{
                        "chart": "doughnut",
                        "names": "region",
                        "values": "revenue",
                        "filters": {{
                            "year": 2023,
                            "price": {{"range": "between 10 and 50"}}
                        }},
                       
                    }}


                    If user queries about the formatting of charts like marker colors, addding title, add text labels. 
                    output should be updating the previous output. 
                    For example if the previous output is :

                    {{
                        "chart" : "grouped bar",
                        "x": "year",
                        "y": "sales",
                        "filters": {{
                            "region": ["North", "South", "East"],
                            "year": {{
                                'range': "last_3_years"
                            }}
                        }},
                        "color": "region",
                        "agg": "sum"    
                    }}

                    Now user has made a query:
                    User: Change the color by using lightsea green and medium grey, and light blue for the region, add labels, title, subtitle, font,
                         adjust height, width, change chart orientation to horizontal, remove the yaxis, hide legend, dont show x axis title etc.
                    :
                    
                    The updated final output after the merging the new output with previous is :

                    {{
                        "chart" : "grouped bar",
                        "x": "year",
                        "y": "sales",
                        "filters": {{
                            "region": ["North", "South", "East"],
                            "year": {{
                                'range': "last_3_years"
                            }}
                        }},
                        "color": "region",
                        "agg": "sum" ,
                        "title": "Main title <br> <sup> subtitle",
                        "text_auto": true, 
                        "color_discrete_map":{{"North": "LightSeaGreen", "South": "Grey", "East": "RoyalBlue"}},
                        "orientation" = "h",
                        "font": {{"family": "Arial", "size": 16, "color:"black"}},
                        "xaxis_title" = "any string"
                        "legend": false,
                        "yaxis": false



                    }}

                    Or of the the user have just queried like this:
                    User: Use color green, blue or red and the updated final output after merging should be: 

                    {{
                        "chart" : "grouped bar",
                        "x": "year",
                        "y": "sales",
                        "filters": {{
                            "region": ["North", "South", "East"],
                            "year": {{
                                'range': "last_3_years"
                            }}
                        }},
                        "color": "region",
                        "agg": "sum" ,
                        "title": "Total sales of last three years by region",
                        "text_auto": true, 
                        "color_discrete_sequence" = ["green", "blue", "red"],
                        "orientation" = "h",
                        "font": {{"family": "Arial", "size": 16, "color:"black"}},
                        "Subtitle": " North, South, East region for last 3 years"

                    }}


                    PLEASE NOTE THAT USER WILL QUERY TO CHANGE THE COLOR IN A GENERIC TERMS THAT MAY NOT BE COMPATIBLE WITH PLOTLY EXPRESS COLOR CONVENTION.
                    SO PROVIDE THE CLOSEST COLOR MATCH AS AN OUTPUT. 
                    for example is user query contains light green then then use "CSS" color code "lightseagreen"

                    Use the color list below to generate the output for the colors:
                    {color_list}

                    Make sure you pick the closest match to the user query regarding color from the above list.

                    One final note, user can ask to change the chart type from bar to pie/doughnut or pie/doughnut,  Then please map the instruction for the bar to pie in a following wa:
                    
                    for bar to pie/ doughnut:
                    "x": "names"
                    "y": "values"

                    for pie/doughnut 
                    "names": "x
                    "value": "y"

                    Another very important note that when you find that user has asked you to create a completely new chart with new context,
                    Please do not use last instruction. Understand it as a fresh new instruction.

                    For example, previously you were creating bar chart and now users asked suddenly a scatter plot or box plot. In this case
                    DONT USE previous instruction. **IGNORE PREVIOUS INSTRUCTION**.

                    Also never parsed the user numberic value line `float(inf)` instead you can put `null'

    

            """),
        HumanMessage(content=user_query)
    ]

    return query_to_instruction_prompt



def get_prompt_to_update_instruction(updated_parsed_instruction: dict, df_columns: list, parsed_instruction: dict):
    
    update_parse_instrucion_prompt = f"""
                You are helpful assistant.

                Given below instruction, a dictionary, from the user query for data visualization:
              
                {updated_parsed_instruction} 
                

                And the following list of columns names from a dataframe:
                {df_columns}

                Your task is to match the **values"" in the dictionary (DO NOT CHANGE THE KEYS) to the correct names **EXACTLY AS THEY APPEAR** in the list
                and update swap the matching column names from the list to the values of the dictionary. 

                If the dictionary {updated_parsed_instruction} is empty then use following dictionary to update:
                {parsed_instruction}

                Gennerally,  {parsed_instruction} is the dictonary that was parsed for the very first user query.

                Matching rules:
                - Case-sensitive match. 
                - Use the closest or most appropriate match from the list
                - DO NOT INVENT OR USE ANY VALUE that is not present in the provide column list. 

                SPECIAL RULES FOR "FILTERS":
                If the dictionary contains a nested "filters" key, match the **keys inside the filters dictionary** to the columns list using the same logic(not the values, just the keys)

                For example:
                if the parsed instruction is trying to filter by country, and the correct column in the dataframe is named as  "Geography", then the output should be:
                "filters": {{"Geography": "some country name"}}

                Return ONLY the update dictionary as **valid JSON**.
                No explanation, no comments, no markdowns, and no Python code clock - just plain JSON. 

                Example ourput:
                {{"x":"Geography", "y": "sales", "chart": "bar"}}

        """
    return update_parse_instrucion_prompt

