# # import streamlit as st
# # import os
# # from dotenv import load_dotenv
# # from PyPDF2 import PdfReader

# # # LangChain / OpenAI
# # from langchain_openai import ChatOpenAI
# # from langchain_core.prompts import load_prompt
# # from openai import OpenAI

# # # Our utility functions (scrape_url and text_to_audio_stream)
# # # Make sure these are defined in your utils.py
# # from utils import scrape_url, text_to_audio_stream

# # # Load environment variables (API keys, etc.)
# # load_dotenv()
# # api_key = os.getenv("OPENAI_API_KEY")
# # if not api_key:
# #     raise ValueError("OpenAI API key is missing. Please check your .env file.")

# # # Initialize the model (GPT-4-turbo, or your chosen LLM)
# # model = ChatOpenAI(model_name="gpt-4-turbo", openai_api_key=api_key)
# # client = OpenAI(api_key=api_key)  # optional separate client if needed

# # # ---------------
# # # SIDEBAR
# # # ---------------
# # st.sidebar.title("Configuration")

# # # 1) Input Method
# # input_method = st.sidebar.radio(
# #     "Choose input method:", 
# #     ["Pre-selected Papers", "Custom Text", "Upload PDF", "Web Search Link"]
# # )

# # content_to_summarize = ""

# # # 2) Handle Each Input Option
# # if input_method == "Pre-selected Papers":
# #     paper_input = st.sidebar.selectbox(
# #         "Select a Paper:",
# #         [
# #             "Select...",
# #             "Attention is All You Need",
# #             "BERT: Pre Training of Deep Bidirectional Transformers",
# #             "GPT-3: Language Models are Few_shot Learners",
# #             "Diffusion Models Beat GANs on Image Synthesis"
# #         ]
# #     )
# #     content_to_summarize = paper_input

# # elif input_method == "Custom Text":
# #     content_to_summarize = st.sidebar.text_area("Enter your text here:", height=150)

# # elif input_method == "Upload PDF":
# #     uploaded_file = st.sidebar.file_uploader("Upload PDF", type=['pdf'])
# #     if uploaded_file:
# #         pdf_text = ""
# #         pdf_reader = PdfReader(uploaded_file)
# #         for page in pdf_reader.pages:
# #             pdf_text += page.extract_text()
# #         if pdf_text.strip():
# #             content_to_summarize = pdf_text
# #         else:
# #             st.sidebar.error("No text could be extracted from the PDF.")

# # else:  # Web Search Link
# #     url_input = st.sidebar.text_input("Paste the web search URL here:")
# #     if url_input:
# #         scraped_content = scrape_url(url_input)
# #         if scraped_content.startswith("Error"):
# #             st.sidebar.error(scraped_content)
# #         else:
# #             # Show a short preview in the sidebar
# #             st.sidebar.info("Content extracted from URL (preview):")
# #             st.sidebar.write(scraped_content[:200] + "...")
# #             content_to_summarize = scraped_content

# # # 3) Style & Length Options
# # style_input = st.sidebar.selectbox(
# #     "Explanation Style",
# #     ["Beginner Friendly", "Technical", "Code_Oriented", "Mathematical"]
# # )
# # length_input = st.sidebar.selectbox(
# #     "Explanation Length",
# #     [
# #         "LinkedIn_post (1-2 paragraphs)",
# #         "Medium length(3-5 paragraphs)",
# #         "Long (detailed explanation)"
# #     ]
# # )

# # # 4) Summarize Button
# # summarize_button = st.sidebar.button("Summarize")

# # # ---------------
# # # MAIN PAGE
# # # ---------------
# # st.title("Summarize & Chat")

# # # Load your prompt template (assuming template.json is in the same folder)
# # template = load_prompt('template.json')

# # # Initialize session_state for chat if not already present
# # if "messages" not in st.session_state:
# #     st.session_state.messages = []

# # # 1) Summarize Logic
# # if summarize_button:
# #     if not content_to_summarize or content_to_summarize == "Select...":
# #         st.warning("Please provide valid content to summarize!")
# #     else:
# #         # Create a chain from the prompt template and the model
# #         chain = template | model

# #         # Invoke the chain with user inputs
# #         result = chain.invoke({
# #             "paper_input": content_to_summarize,
# #             "style_input": style_input,
# #             "length_input": length_input,
# #         })

# #         summary_text = result.content

# #         st.subheader("Summary")
# #         st.write(summary_text)

# #         # Generate audio for the summary
# #         audio_stream = text_to_audio_stream(summary_text)
# #         if isinstance(audio_stream, str) and audio_stream.startswith("Error"):
# #             st.error("Audio generation error: " + audio_stream)
# #         else:
# #             st.audio(audio_stream, format="audio/mp3")

# #         # Reset or clear old conversation, then add system context
# #         st.session_state.messages.clear()
# #         st.session_state.messages.append({
# #             "role": "system",
# #             "content": f"Summary context: {summary_text}"
# #         })

# # # 2) Chat / Q&A
# # if st.session_state.messages:
# #     st.subheader("Follow-up Questions / Chat")

# #     user_query = st.text_input("Your question or instruction:")
# #     if st.button("Send"):
# #         if user_query.strip():
# #             # Add the user query to the conversation
# #             st.session_state.messages.append({
# #                 "role": "user",
# #                 "content": user_query
# #             })

# #             # Get the model response (all messages as context)
# #             response = model(st.session_state.messages)
# #             ai_response = response.content

# #             # Append the assistant's response
# #             st.session_state.messages.append({
# #                 "role": "assistant",
# #                 "content": ai_response
# #             })

# #             # Generate audio for the assistant response
# #             audio_resp = text_to_audio_stream(ai_response)
# #             if isinstance(audio_resp, str) and audio_resp.startswith("Error"):
# #                 st.error("Audio generation error: " + audio_resp)
# #             else:
# #                 st.audio(audio_resp, format="audio/mp3")

# #     # Display the conversation
# #     st.write("---")
# #     for msg in st.session_state.messages:
# #         if msg["role"] == "system":
# #             st.markdown(f"_System context:_ {msg['content']}")
# #         elif msg["role"] == "user":
# #             st.write(f"**You:** {msg['content']}")
# #         else:  # assistant
# #             st.write(f"**Assistant:** {msg['content']}")

# import streamlit as st
# import os
# from dotenv import load_dotenv
# from PyPDF2 import PdfReader

# # LangChain / OpenAI
# from langchain_openai import ChatOpenAI
# from langchain_core.prompts import load_prompt
# from openai import OpenAI

# # Our utility functions (scrape_url and text_to_audio_stream)
# # Make sure these are defined in your utils.py
# from utils import scrape_url, text_to_audio_stream

# # Load environment variables (API keys, etc.)
# load_dotenv()
# api_key = os.getenv("OPENAI_API_KEY")
# if not api_key:
#     raise ValueError("OpenAI API key is missing. Please check your .env file.")

# # Initialize the model (GPT-4-turbo, or your chosen LLM)
# model = ChatOpenAI(model_name="gpt-4-turbo", openai_api_key=api_key)
# client = OpenAI(api_key=api_key)  # optional separate client if needed

# # ---------------
# # SIDEBAR
# # ---------------
# st.sidebar.title("Configuration")

# # 1) Input Method
# input_method = st.sidebar.radio(
#     "Choose input method:", 
#     ["Pre-selected Papers", "Custom Text", "Upload PDF", "Web Search Link"]
# )

# content_to_summarize = ""

# # 2) Handle Each Input Option
# if input_method == "Pre-selected Papers":
#     paper_input = st.sidebar.selectbox(
#         "Select a Paper:",
#         [
#             "Select...",
#             "Attention is All You Need",
#             "BERT: Pre Training of Deep Bidirectional Transformers",
#             "GPT-3: Language Models are Few_shot Learners",
#             "Diffusion Models Beat GANs on Image Synthesis"
#         ]
#     )
#     content_to_summarize = paper_input

# elif input_method == "Custom Text":
#     content_to_summarize = st.sidebar.text_area("Enter your text here:", height=150)

# elif input_method == "Upload PDF":
#     uploaded_file = st.sidebar.file_uploader("Upload PDF", type=['pdf'])
#     if uploaded_file:
#         pdf_text = ""
#         pdf_reader = PdfReader(uploaded_file)
#         for page in pdf_reader.pages:
#             pdf_text += page.extract_text()
#         if pdf_text.strip():
#             content_to_summarize = pdf_text
#         else:
#             st.sidebar.error("No text could be extracted from the PDF.")

# else:  # Web Search Link
#     url_input = st.sidebar.text_input("Paste the web search URL here:")
#     if url_input:
#         scraped_content = scrape_url(url_input)
#         if scraped_content.startswith("Error"):
#             st.sidebar.error(scraped_content)
#         else:
#             # Show a short preview in the sidebar
#             st.sidebar.info("Content extracted from URL (preview):")
#             st.sidebar.write(scraped_content[:200] + "...")
#             content_to_summarize = scraped_content

# # 3) Style & Length Options
# style_input = st.sidebar.selectbox(
#     "Explanation Style",
#     ["Beginner Friendly", "Technical", "Code_Oriented", "Mathematical"]
# )
# length_input = st.sidebar.selectbox(
#     "Explanation Length",
#     [
#         "LinkedIn_post (1-2 paragraphs)",
#         "Medium length(3-5 paragraphs)",
#         "Long (detailed explanation)"
#     ]
# )

# # 4) Summarize Button
# summarize_button = st.sidebar.button("Summarize")

# # ---------------
# # MAIN PAGE
# # ---------------
# st.title("Summarize & Chat")

# # Load your prompt template (assuming template.json is in the same folder)
# template = load_prompt('template.json')

# # Initialize session_state for chat if not already present
# if "messages" not in st.session_state:
#     st.session_state.messages = []

# # 1) Summarize Logic
# if summarize_button:
#     if not content_to_summarize or content_to_summarize == "Select...":
#         st.warning("Please provide valid content to summarize!")
#     else:
#         # Create a chain from the prompt template and the model
#         chain = template | model

#         # Invoke the chain with user inputs
#         result = chain.invoke({
#             "paper_input": content_to_summarize,
#             "style_input": style_input,
#             "length_input": length_input,
#         })

#         summary_text = result.content

#         st.subheader("Summary")
#         st.write(summary_text)

#         # Generate audio for the summary
#         audio_stream = text_to_audio_stream(summary_text)
#         if isinstance(audio_stream, str) and audio_stream.startswith("Error"):
#             st.error("Audio generation error: " + audio_stream)
#         else:
#             st.audio(audio_stream, format="audio/mp3")

#         # Reset or clear old conversation, then add system context
#         st.session_state.messages.clear()
#         st.session_state.messages.append({
#             "role": "system",
#             "content": f"Summary context: {summary_text}"
#         })

# # 2) Chat / Q&A
# if st.session_state.messages:
#     st.subheader("Follow-up Questions / Chat")

#     user_query = st.text_input("Your question or instruction:")
#     if st.button("Send"):
#         if user_query.strip():
#             # Add the user query to the conversation
#             st.session_state.messages.append({
#                 "role": "user",
#                 "content": user_query
#             })

#             # Get the model response (all messages as context)
#             response = model(st.session_state.messages)
#             ai_response = response.content

#             # Append the assistant's response
#             st.session_state.messages.append({
#                 "role": "assistant",
#                 "content": ai_response
#             })

#             # Generate audio for the assistant response
#             audio_resp = text_to_audio_stream(ai_response)
#             if isinstance(audio_resp, str) and audio_resp.startswith("Error"):
#                 st.error("Audio generation error: " + audio_resp)
#             else:
#                 st.audio(audio_resp, format="audio/mp3")

#     # Display the conversation, skipping system messages
#     st.write("---")
#     for msg in st.session_state.messages:
#         if msg["role"] == "system":
#             # Skip system messages, don't display them to the user
#             continue
#         elif msg["role"] == "user":
#             st.write(f"**You:** {msg['content']}")
#         else:  # assistant
#             st.write(f"**Assistant:** {msg['content']}")

import streamlit as st
import os
import time
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import json

# LangChain / OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import load_prompt
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import SequentialChain, LLMChain
from langchain.prompts import PromptTemplate
from openai import OpenAI

# Our utility functions
from utils import scrape_url, text_to_audio_stream

# Load environment variables (API keys, etc.)
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    raise ValueError("OpenAI API key is missing. Please check your .env file.")

# Initialize the model (GPT-4-turbo, or your chosen LLM)
model = ChatOpenAI(model_name="gpt-4-turbo", openai_api_key=api_key)
client = OpenAI(api_key=api_key)  # optional separate client if needed

# Initialize session state variables
if "messages" not in st.session_state:
    st.session_state.messages = []  # Chat messages
    
if "summaries" not in st.session_state:
    st.session_state.summaries = []  # Stored summaries
    
if "current_summary" not in st.session_state:
    st.session_state.current_summary = ""  # Most recent summary

if "key_concepts" not in st.session_state:
    st.session_state.key_concepts = []  # Extracted key concepts

if "visualization_data" not in st.session_state:
    st.session_state.visualization_data = {}  # Data for visualizations

if "summary_rating" not in st.session_state:
    st.session_state.summary_rating = {}  # User ratings of summaries

# Page configuration
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS to improve appearance
st.markdown("""
<style>
    .main .block-container {padding-top: 2rem;}
    .stButton button {width: 100%;}
    .summary-box {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 10px;
    }
    .chat-user {
        background-color: #e6f3ff;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    .chat-assistant {
        background-color: #f0f0f0;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

# Function to extract key concepts from text
def extract_key_concepts(text):
    concept_prompt = PromptTemplate(
        template="""Extract the 5-7 most important key concepts from this text. 
        Format the output as a JSON list of objects with 'concept' and 'description' fields.
        
        TEXT: {text}
        
        KEY CONCEPTS (JSON format):""",
        input_variables=["text"]
    )
    
    concept_chain = concept_prompt | model | StrOutputParser()
    
    try:
        result = concept_chain.invoke({"text": text})
        concepts = json.loads(result)
        return concepts
    except Exception as e:
        st.error(f"Error extracting concepts: {e}")
        return []

# Function to generate visualization data
def generate_visualization_data(text, style):
    viz_prompt = PromptTemplate(
        template="""Analyze this text and generate data suitable for visualization. 
        If the content discusses measurements, statistics, or quantities, extract those.
        If not, identify 5-8 main topics and assign them relative importance scores (1-10).
        
        Format the output as a JSON object with 'type' (either 'bar', 'pie', or 'line') 
        and 'data' (an array of objects with 'label' and 'value' properties).
        
        TEXT: {text}
        STYLE: {style}
        
        VISUALIZATION DATA (JSON format):""",
        input_variables=["text", "style"]
    )
    
    viz_chain = viz_prompt | model | StrOutputParser()
    
    try:
        result = viz_chain.invoke({"text": text, "style": style})
        viz_data = json.loads(result)
        return viz_data
    except Exception as e:
        st.error(f"Error generating visualization data: {e}")
        return {"type": "bar", "data": []}

# ---------------
# SIDEBAR
# ---------------
with st.sidebar:
    st.title("AI Research Assistant")
    
    tabs = st.tabs(["Input", "Settings", "Export"])
    
    with tabs[0]:  # Input tab
        # 1) Input Method
        input_method = st.radio(
            "Choose input method:", 
            ["Pre-selected Papers", "Custom Text", "Upload PDF", "Web Search Link"]
        )
        
        content_to_summarize = ""
        
        # 2) Handle Each Input Option
        if input_method == "Pre-selected Papers":
            paper_input = st.selectbox(
                "Select a Paper:",
                [
                    "Select...",
                    "Attention is All You Need",
                    "BERT: Pre Training of Deep Bidirectional Transformers",
                    "GPT-3: Language Models are Few_shot Learners",
                    "Diffusion Models Beat GANs on Image Synthesis"
                ]
            )
            content_to_summarize = paper_input
        
        elif input_method == "Custom Text":
            content_to_summarize = st.text_area("Enter your text here:", height=150)
        
        elif input_method == "Upload PDF":
            uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
            if uploaded_file:
                with st.spinner("Extracting text from PDF..."):
                    pdf_text = ""
                    pdf_reader = PdfReader(uploaded_file)
                    for page in pdf_reader.pages:
                        pdf_text += page.extract_text()
                    if pdf_text.strip():
                        content_to_summarize = pdf_text
                        st.success(f"PDF processed: {len(pdf_reader.pages)} pages extracted")
                    else:
                        st.error("No text could be extracted from the PDF.")
        
        else:  # Web Search Link
            url_input = st.text_input("Paste the web search URL here:")
            if url_input:
                with st.spinner("Scraping content..."):
                    scraped_content = scrape_url(url_input)
                    if scraped_content.startswith("Error"):
                        st.error(scraped_content)
                    else:
                        # Show a short preview in the sidebar
                        st.success("Content extracted from URL")
                        st.markdown(f"**Preview:** {scraped_content[:100]}...")
                        content_to_summarize = scraped_content
    
    with tabs[1]:  # Settings tab
        # Style & Length Options
        style_input = st.selectbox(
            "Explanation Style",
            ["Beginner Friendly", "Technical", "Code_Oriented", "Mathematical"]
        )
        length_input = st.selectbox(
            "Explanation Length",
            [
                "LinkedIn_post (1-2 paragraphs)",
                "Medium length(3-5 paragraphs)",
                "Long (detailed explanation)"
            ]
        )
        
        # Advanced options
        st.subheader("Advanced Options")
        extract_concepts = st.checkbox("Extract key concepts", value=True)
        create_visualization = st.checkbox("Generate visualizations", value=True)
        enable_audio = st.checkbox("Enable audio output", value=True)
        
        # Model settings
        model_temperature = st.slider("Model Temperature", 0.0, 1.0, 0.7, 0.1)
        model = ChatOpenAI(
            model_name="gpt-4-turbo", 
            openai_api_key=api_key,
            temperature=model_temperature
        )
    
    with tabs[2]:  # Export tab
        st.subheader("Export Options")
        export_format = st.radio("Export format", ["Markdown", "PDF", "JSON"])
        
        if st.button("Export All Summaries"):
            if not st.session_state.summaries:
                st.warning("No summaries to export yet.")
            else:
                # This would be replaced with actual export functionality
                st.success(f"Exported {len(st.session_state.summaries)} summaries in {export_format} format!")
                # In a real app, we'd generate the file and provide a download link
                # st.download_button("Download", data, file_name=f"summaries.{format}")
    
    # Summarize Button (outside of tabs)
    summarize_button = st.button("🚀 Generate Summary", use_container_width=True)

# ---------------
# MAIN PAGE
# ---------------
# Use columns for better layout
col1, col2 = st.columns([3, 1])

with col1:
    st.title("AI Research Assistant")
    
    # Load your prompt template
    template = load_prompt('template.json')
    
    # 1) Summarize Logic
    if summarize_button:
        if not content_to_summarize or content_to_summarize == "Select...":
            st.warning("Please provide valid content to summarize!")
        else:
            with st.spinner("Generating summary..."):
                # Create a chain from the prompt template and the model
                chain = template | model
                
                # Invoke the chain with user inputs
                result = chain.invoke({
                    "paper_input": content_to_summarize,
                    "style_input": style_input,
                    "length_input": length_input,
                })
                
                summary_text = result.content
                
                # Store current summary and add to summaries list
                st.session_state.current_summary = summary_text
                summary_id = len(st.session_state.summaries) + 1
                
                new_summary = {
                    "id": summary_id,
                    "content": content_to_summarize[:100] + "..." if len(content_to_summarize) > 100 else content_to_summarize,
                    "style": style_input,
                    "length": length_input,
                    "summary": summary_text,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                
                st.session_state.summaries.append(new_summary)
                
                # Extract key concepts if enabled
                if extract_concepts:
                    with st.spinner("Extracting key concepts..."):
                        concepts = extract_key_concepts(summary_text)
                        st.session_state.key_concepts = concepts
                
                # Generate visualization data if enabled
                if create_visualization:
                    with st.spinner("Generating visualization data..."):
                        viz_data = generate_visualization_data(summary_text, style_input)
                        st.session_state.visualization_data = viz_data
                
                # Update system message with all summaries context
                if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
                    st.session_state.messages[0]["content"] = f"Summary context: {summary_text}"
                else:
                    st.session_state.messages.insert(0, {
                        "role": "system",
                        "content": f"Summary context: {summary_text}"
                    })
                
                st.success("Summary generated successfully!")

    # 2) Display Current Summary
    if st.session_state.current_summary:
        st.subheader("Current Summary")
        
        # Display the summary in a nice box
        st.markdown(f"<div class='summary-box'>{st.session_state.current_summary}</div>", unsafe_allow_html=True)
        
        # Summary controls
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            if enable_audio:
                if st.button("🔊 Listen to Summary"):
                    with st.spinner("Generating audio..."):
                        audio_stream = text_to_audio_stream(st.session_state.current_summary)
                        if isinstance(audio_stream, str) and audio_stream.startswith("Error"):
                            st.error("Audio generation error: " + audio_stream)
                        else:
                            st.audio(audio_stream, format="audio/mp3")
        
        with col_b:
            if st.button("📋 Copy to Clipboard"):
                # This is a placeholder - actual clipboard functionality requires JavaScript
                st.info("Summary copied to clipboard! (In a real app, this would use JavaScript)")
        
        with col_c:
            rating = st.select_slider(
                "Rate this summary:", 
                options=["Poor", "Fair", "Good", "Very Good", "Excellent"],
                value="Good"
            )
            if st.session_state.summaries:
                st.session_state.summary_rating[len(st.session_state.summaries)] = rating
        
        # Display key concepts if available
        if st.session_state.key_concepts:
            st.subheader("Key Concepts")
            concepts_cols = st.columns(3)
            
            for i, concept in enumerate(st.session_state.key_concepts):
                col_idx = i % 3
                with concepts_cols[col_idx]:
                    st.markdown(f"**{concept['concept']}**")
                    st.markdown(f"{concept['description']}")
                    st.markdown("---")
    
    # 3) Previous Summaries
    if len(st.session_state.summaries) > 1:
        with st.expander("Previous Summaries"):
            for i, summary in enumerate(st.session_state.summaries[:-1]):  # All except current
                st.markdown(f"### Summary {i+1}: {summary['content']}")
                st.markdown(f"**Style:** {summary['style']} | **Length:** {summary['length']} | **Created:** {summary['timestamp']}")
                st.markdown(summary['summary'])
                st.markdown("---")
    
    # 4) Chat / Q&A Section
    if st.session_state.messages:
        st.subheader("Chat & Questions")
        
        # Chat input
        user_query = st.text_input("Ask a question about the content:", key="chat_input")
        send_col, clear_col = st.columns([3, 1])
        
        with send_col:
            send_pressed = st.button("Send Question", use_container_width=True)
        
        with clear_col:
            if st.button("Clear Chat", use_container_width=True):
                # Keep only the system message
                if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
                    system_msg = st.session_state.messages[0]
                    st.session_state.messages = [system_msg]
                else:
                    st.session_state.messages = []
                st.experimental_rerun()
        
        if send_pressed:
            if user_query.strip():
                # Add the user query to the conversation
                st.session_state.messages.append({
                    "role": "user",
                    "content": user_query
                })
                
                with st.spinner("Thinking..."):
                    # Get the model response
                    response = model(st.session_state.messages)
                    ai_response = response.content
                
                # Append the assistant's response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": ai_response
                })
                
                # Generate audio for the assistant response if enabled
                if enable_audio:
                    audio_resp = text_to_audio_stream(ai_response)
                    if not isinstance(audio_resp, str) or not audio_resp.startswith("Error"):
                        st.audio(audio_resp, format="audio/mp3", key=f"audio_{len(st.session_state.messages)}")
                
                # Clear the input
                st.experimental_rerun()
        
        # Display the conversation, skipping system messages
        st.markdown("### Conversation")
        for msg in st.session_state.messages:
            if msg["role"] == "system":
                # Skip system messages in the display
                continue
            elif msg["role"] == "user":
                st.markdown(f"<div class='chat-user'><strong>You:</strong> {msg['content']}</div>", unsafe_allow_html=True)
            else:  # assistant
                st.markdown(f"<div class='chat-assistant'><strong>Assistant:</strong> {msg['content']}</div>", unsafe_allow_html=True)

# Sidebar for additional features and visualizations
with col2:
    # Visualizations
    if st.session_state.visualization_data and "type" in st.session_state.visualization_data:
        st.subheader("Visualization")
        
        viz_data = st.session_state.visualization_data
        viz_type = viz_data.get("type", "bar")
        data = viz_data.get("data", [])
        
        if data:
            # Convert data to pandas DataFrame for easier visualization
            df = pd.DataFrame(data)
            
            # Create the appropriate chart
            fig, ax = plt.subplots(figsize=(5, 4))
            
            if viz_type == "bar":
                ax.bar(df["label"], df["value"], color="skyblue")
                ax.set_xticklabels(df["label"], rotation=45, ha="right")
            elif viz_type == "pie":
                ax.pie(df["value"], labels=df["label"], autopct="%1.1f%%", startangle=90)
                ax.axis("equal")
            elif viz_type == "line":
                ax.plot(df["label"], df["value"], marker="o", linestyle="-", color="green")
            
            ax.set_title("Content Analysis")
            plt.tight_layout()
            st.pyplot(fig)
    
    # Progress tracker
    if st.session_state.summaries:
        st.subheader("Learning Progress")
        
        # Show number of summaries and concepts
        st.info(f"Summaries: {len(st.session_state.summaries)} | Concepts: {len(st.session_state.key_concepts)}")
        
        # Show a progress bar based on interactions
        total_interactions = len([m for m in st.session_state.messages if m["role"] == "user"])
        st.progress(min(1.0, total_interactions / 10))  # Progress caps at 10 interactions
        
        # Reference section
        st.subheader("References")
        st.markdown("- [Documentation](https://example.com)")
        st.markdown("- [Tutorial](https://example.com/tutorial)")
        st.markdown("- [Related Papers](https://example.com/papers)")

# Footer
st.markdown("---")
st.markdown("**AI Research Assistant** | Powered by GPT-4-turbo | © 2025")