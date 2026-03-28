# from langchain_openai import ChatOpenAI
# import streamlit as st
# from dotenv import load_dotenv
# from langchain_core.prompts import PromptTemplate, load_prompt
# from PyPDF2 import PdfReader
# import os
# from dotenv import load_dotenv
# from openai import OpenAI 

# # Load environment variables from .env file
# load_dotenv()

# # Retrieve OpenAI API key from environment variables
# api_key = os.getenv("OPENAI_API_KEY")

# if not api_key:
#     raise ValueError("OpenAI API key is missing. Please check your .env file.")

# # Initialize the LangChain OpenAI model with GPT-4-turbo
# model = ChatOpenAI(model_name="gpt-4-turbo", openai_api_key=api_key)

# # Initialize OpenAI client separately (if needed)
# client = OpenAI(api_key=api_key)  # Ensures both use the same API key

# # Add input method selection
# input_method = st.radio("Choose input method:", ["Pre-selected Papers", "Custom Text", "Upload PDF"])

# if input_method == "Pre-selected Papers":
#     # Existing paper selection logic
#     paper_input = st.selectbox("Select Research Paper Name",["Select...","Attention is all you need","BERT: Pre Training of Deep Bidirectional Transformers",
#                                                          "GPT-3: Lnaguage Models are Few_shot Learners","Diffusion Models Beat GANs on Image Synthesis"])
#     content_to_summarize = paper_input

# elif input_method == "Custom Text":
#     # Add text area for custom input
#     content_to_summarize = st.text_area("Enter your text here:", height=200)

# else:  # Upload PDF
#     # Add PDF upload functionality
#     uploaded_file = st.file_uploader("Upload your PDF", type=['pdf'])
#     content_to_summarize = ""
#     if uploaded_file is not None:
#         pdf_reader = PdfReader(uploaded_file)
#         for page in pdf_reader.pages:
#             content_to_summarize += page.extract_text()
#         if content_to_summarize.strip():
#             st.success("PDF uploaded and text extracted successfully!")

# # Rest of the styling options
# style_input = st.selectbox("Select Explanation Style",["Beginner Friendly","Technical","Code_Oriented", "Mathematical"])

# length_input = st.selectbox("Select Explanation Length",["LinkedIn_post (1-2 paragraphs)","Medium length(3-5 paragraphs)",
#                                                           "Long (detailed explanation)"])

# ## templates
# template = load_prompt('template.json')

# if st.button("Summarize"):
#     # Validate that there's content to summarize
#     if not content_to_summarize or content_to_summarize == "Select...":
#         st.error("Please provide content to summarize!")
#     else:
#         chain = template | model
#         result = chain.invoke({
#             "paper_input": content_to_summarize,
#             "style_input": style_input,
#             "length_input": length_input,
#         })
#         st.write(result.content)
    
