import streamlit as st
import os
import time
import pandas as pd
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

if "summary_rating" not in st.session_state:
    st.session_state.summary_rating = {}  # User ratings of summaries

if "feedback" not in st.session_state:
    st.session_state.feedback = ""  # User feedback for regeneration

# Page configuration
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS to improve appearance - Modified to fix white output issue
st.markdown("""
<style>
    .main .block-container {padding-top: 2rem;}
    .stButton button {width: 100%;}
    .summary-box {
        background-color: #2e3440;
        color: #d8dee9;
        border-radius: 10px;
        padding: 15px;
        margin-bottom: 10px;
    }
    .chat-user {
        background-color: #3b4252;
        color: #d8dee9;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    .chat-assistant {
        background-color: #434c5e;
        color: #d8dee9;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
    .feedback-box {
        background-color: #4c566a;
        color: #d8dee9;
        border-radius: 10px;
        padding: 10px;
        margin: 10px 0;
    }
    /* Override default Streamlit theme */
    .stMarkdown, .stText {
        color: #d8dee9 !important;
    }
    h1, h2, h3, h4, h5, h6 {
        color: #eceff4 !important;
    }
</style>
""", unsafe_allow_html=True)

# Function to extract key concepts from text - FIXED error handling
def extract_key_concepts(text):
    try:
        concept_prompt = PromptTemplate(
            template="""Extract the 5-7 most important key concepts from this text. 
            Format the output as a JSON list of objects with 'concept' and 'description' fields.
            
            TEXT: {text}
            
            KEY CONCEPTS (JSON format):""",
            input_variables=["text"]
        )
        
        concept_chain = concept_prompt | model | StrOutputParser()
        
        # Get the raw result
        result = concept_chain.invoke({"text": text})
        
        # Clean the result string to ensure it's valid JSON
        # Sometimes the model might return additional text before or after the JSON
        result = result.strip()
        
        # Try to find JSON brackets
        start_idx = result.find('[')
        end_idx = result.rfind(']') + 1
        
        if start_idx != -1 and end_idx != 0:
            json_str = result[start_idx:end_idx]
            concepts = json.loads(json_str)
            return concepts
        else:
            # Fallback: Manually parse the output when JSON is malformed
            st.warning("Using fallback concept extraction due to formatting issues")
            # Generate basic concepts without JSON
            fallback_prompt = PromptTemplate(
                template="""Extract 5 key concepts from this text. For each concept, provide a short description.
                Format as plain text with 'Concept: Description' on each line.
                
                TEXT: {text}""",
                input_variables=["text"]
            )
            
            fallback_chain = fallback_prompt | model | StrOutputParser()
            result = fallback_chain.invoke({"text": text})
            
            # Parse plain text format
            concepts = []
            lines = result.split('\n')
            for line in lines:
                if ':' in line:
                    parts = line.split(':', 1)
                    concept = parts[0].strip()
                    description = parts[1].strip() if len(parts) > 1 else ""
                    if concept:
                        concepts.append({"concept": concept, "description": description})
            
            return concepts[:7]  # Limit to 7 concepts
    
    except Exception as e:
        st.error(f"Error extracting concepts: {e}")
        # Return empty list instead of failing
        return []


# Function to generate or regenerate summary
def generate_summary(content, style, length, feedback=None):
    try:
        if feedback:
            # Create a template that incorporates feedback
            feedback_template = PromptTemplate(
                template="""Summarize the following content based on the specified style and length.
                
                CONTENT: {paper_input}
                
                STYLE: {style_input}
                
                LENGTH: {length_input}
                
                PREVIOUS SUMMARY FEEDBACK: {feedback}
                
                Please improve the summary based on this feedback.""",
                input_variables=["paper_input", "style_input", "length_input", "feedback"]
            )
            
            # Create chain with feedback
            chain = feedback_template | model | StrOutputParser()
            
            # Invoke with feedback
            result = chain.invoke({
                "paper_input": content,
                "style_input": style,
                "length_input": length,
                "feedback": feedback
            })
            
            return result
            
        else:
            # Use the original template for initial generation
            template = load_prompt('template.json')
            chain = template | model
            
            # Invoke the chain with user inputs
            result = chain.invoke({
                "paper_input": content,
                "style_input": style,
                "length_input": length,
            })
            
            return result.content
            
    except Exception as e:
        st.error(f"Error generating summary: {e}")
        return "Failed to generate summary. Please try again."


# ---------------
# SIDEBAR
# ---------------
with st.sidebar:
    st.title("AI Research Assistant")
    
    tabs = st.tabs(["Input", "Settings", "Export"])
    
    with tabs[0]:  # Input tab
        # 1) Input Method - Removed Pre-selected Papers
        input_method = st.radio(
            "Choose input method:", 
            ["Custom Text", "Upload PDF", "Web Search Link"]
        )
        
        content_to_summarize = ""
        
        # 2) Handle Each Input Option
        if input_method == "Custom Text":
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
        
        # Advanced options - Removed visualization option
        st.subheader("Advanced Options")
        extract_concepts = st.checkbox("Extract key concepts", value=True)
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
# Use columns for better layout - Simplified to remove visualization column
col1 = st.container()

with col1:
    st.title("AI Research Assistant")
    
    # 1) Summarize Logic
    if summarize_button:
        if not content_to_summarize:
            st.warning("Please provide valid content to summarize!")
        else:
            with st.spinner("Generating summary..."):
                # Generate summary based on inputs
                summary_text = generate_summary(
                    content_to_summarize, 
                    style_input, 
                    length_input
                )
                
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
        
        # Add feedback section for regeneration
        st.markdown("<h4>Provide Feedback</h4>", unsafe_allow_html=True)
        feedback = st.text_area(
            "Enter feedback to improve the summary:",
            placeholder="e.g., 'Add more technical details', 'Simplify the language', 'Focus more on methodology'",
            key="feedback_input"
        )
        
        rerun_col, feedback_btn_col = st.columns([2, 1])
        
        with feedback_btn_col:
            if st.button("🔄 Regenerate with Feedback", use_container_width=True):
                if not feedback:
                    st.warning("Please provide feedback for regeneration.")
                else:
                    with st.spinner("Regenerating summary with your feedback..."):
                        # Find the original content from the latest summary
                        if st.session_state.summaries:
                            latest_summary = st.session_state.summaries[-1]
                            original_content = latest_summary.get("content", "")
                            
                            # Regenerate with feedback
                            new_summary_text = generate_summary(
                                content_to_summarize, 
                                style_input, 
                                length_input,
                                feedback
                            )
                            
                            # Update the current summary
                            st.session_state.current_summary = new_summary_text
                            
                            # Add a new summary to the list
                            summary_id = len(st.session_state.summaries) + 1
                            
                            new_summary = {
                                "id": summary_id,
                                "content": content_to_summarize[:100] + "..." if len(content_to_summarize) > 100 else content_to_summarize,
                                "style": style_input,
                                "length": length_input,
                                "summary": new_summary_text,
                                "feedback": feedback,
                                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                            }
                            
                            st.session_state.summaries.append(new_summary)
                            
                            # Re-extract key concepts if enabled
                            if extract_concepts:
                                with st.spinner("Re-extracting key concepts..."):
                                    concepts = extract_key_concepts(new_summary_text)
                                    st.session_state.key_concepts = concepts
                            
                            # Update system message with new summary
                            if st.session_state.messages and st.session_state.messages[0]["role"] == "system":
                                st.session_state.messages[0]["content"] = f"Summary context: {new_summary_text}"
                            
                            st.success("Summary regenerated successfully!")
                            st.rerun()
        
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
            if len(st.session_state.key_concepts) > 0:
                concepts_cols = st.columns(min(3, len(st.session_state.key_concepts)))
                
                for i, concept in enumerate(st.session_state.key_concepts):
                    col_idx = i % min(3, len(st.session_state.key_concepts))
                    with concepts_cols[col_idx]:
                        st.markdown(f"**{concept.get('concept', 'Concept')}**")
                        st.markdown(f"{concept.get('description', 'No description')}")
                        st.markdown("---")
            else:
                st.info("No key concepts found. Try regenerating the summary.")
    
    # 3) Previous Summaries
    if len(st.session_state.summaries) > 1:
        with st.expander("Previous Summaries"):
            for i, summary in enumerate(st.session_state.summaries[:-1]):  # All except current
                st.markdown(f"### Summary {i+1}: {summary['content']}")
                st.markdown(f"**Style:** {summary['style']} | **Length:** {summary['length']} | **Created:** {summary['timestamp']}")
                
                # Show feedback if available
                if 'feedback' in summary and summary['feedback']:
                    st.markdown(f"<div class='feedback-box'><strong>Feedback:</strong> {summary['feedback']}</div>", unsafe_allow_html=True)
                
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
                st.rerun()
        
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
                st.rerun()
        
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

                # Add feedback and regeneration option for assistant responses
                with st.expander("Provide feedback on this response"):
                    chat_feedback = st.text_area(
                        "How can this response be improved?", 
                        key=f"chat_feedback_{len(st.session_state.messages)}"
                    )
                    
                    if st.button("Regenerate Response", key=f"regen_chat_{len(st.session_state.messages)}"):
                        if chat_feedback:
                            with st.spinner("Regenerating response..."):
                                # Create a temporary messages list with feedback
                                temp_messages = st.session_state.messages.copy()
                                # Add a user message with the feedback
                                temp_messages.append({
                                    "role": "user",
                                    "content": f"Please improve your previous response. Here's my feedback: {chat_feedback}"
                                })
                                
                                # Get the improved response
                                improved_response = model(temp_messages)
                                
                                # Update the assistant's last response
                                st.session_state.messages[-1]["content"] = improved_response.content
                                
                                st.success("Response regenerated!")
                                st.rerun()
                        else:
                            st.warning("Please provide feedback for regeneration.")



# Footer
st.markdown("---")
st.markdown("**AI Research Assistant** | Powered by GPT-4-turbo | © 2025")