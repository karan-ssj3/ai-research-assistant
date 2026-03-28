# from langchain_core.prompts import PromptTemplate

# template = PromptTemplate(
#     input_variables=["paper_input", "style_input", "length_input", "input_type"],
#     template="""
#     You are an expert at analyzing and explaining complex content with clarity and precision.
    
#     {% if input_type == 'pre_selected' %}
#     Your task is to analyze the research paper titled "{paper_input}" while strictly adhering to the following specifications:
#     {% else %}
#     Your task is to analyze and summarize the following content while strictly adhering to the following specifications:
    
#     Content: {paper_input}
#     {% endif %}

#     - **Explanation Style:** {style_input}
    
#       - **Beginner Friendly:** Provide a clear overview, highlighting main components and core ideas. Break down complex concepts into simple terms, using minimal jargon and relatable examples to make it accessible to a broad audience.
      
#       - **Technical:** Deliver a precise and detailed explanation using appropriate terminology. Include technical details while maintaining clarity through well-chosen analogies and structured explanation of complex ideas.
      
#       - **Code-Oriented:** Focus on implementation aspects and practical applications. Discuss relevant algorithms, data structures, and system architectures. Where applicable, explain how the concepts could be implemented in code.
      
#       - **Mathematical:** Provide a rigorous explanation with emphasis on mathematical foundations. Present key equations and their implications, breaking down complex mathematical concepts into understandable components while maintaining mathematical precision.

#     - **Explanation Length:** {length_input}
    
#       - **LinkedIn Post:** A concise yet engaging summary (1-2 paragraphs) that captures the essential points and key takeaways in a professional, accessible manner.
      
#       - **Medium Length:** A balanced explanation (3-5 paragraphs) covering the main ideas, methodology, and implications with enough detail to provide clear understanding without overwhelming depth.
      
#       - **Long (detailed explanation):** A comprehensive analysis that thoroughly explores the content, including detailed examination of methodology, technical aspects, practical implications, and potential applications or impact in the field.

#     Ensure your response:
#     1. Maintains a coherent narrative structure
#     2. Adapts the technical depth to match the chosen style
#     3. Provides appropriate context for understanding
#     4. Highlights practical implications where relevant
#     5. Stays within the specified length constraints while covering essential information
#     """,
#     validate_template=True
# )

# template.save('template.json')

from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["paper_input", "style_input", "length_input", "input_type"],
    template="""
    You are an expert at analyzing and explaining complex content with clarity and precision.
    
    {% if input_type == 'pre_selected' %}
    Your task is to analyze the research paper titled "{paper_input}" while strictly adhering to the following specifications:
    {% else %}
    Your task is to analyze and summarize the following content while strictly adhering to the following specifications:
    
    Content: {paper_input}
    {% endif %}
    
    - **Explanation Style:** {style_input}
    
        - **Beginner Friendly:** Provide a clear overview using simple language that a high school student could understand. Break down complex concepts into intuitive analogies and real-world examples. Avoid technical jargon entirely, or when necessary, immediately define terms in plain language. Use storytelling techniques to maintain engagement, and include "In other words..." sections after complex ideas. Include 2-3 visual metaphors to aid understanding. End with a "Key Takeaways" section highlighting 3-5 main points.
        
        - **Technical:** Deliver a precise and detailed explanation using proper domain-specific terminology. Include implementation details, methodologies, and technical specifications relevant to practitioners in the field. Structure your explanation logically, progressing from foundational concepts to advanced applications. Include specific metrics, parameters, or benchmarks where applicable. Compare and contrast with existing approaches in the field. Assume the reader has background knowledge but provide sufficient context for specialized terms.
        
        - **Code_Oriented:** Focus primarily on implementation aspects with clear, production-ready code patterns and examples. Discuss system architecture, design patterns, and data structures. Explain algorithmic complexity and performance considerations. Address potential edge cases and error handling. Where relevant, compare implementation approaches across different languages or frameworks. Discuss optimization strategies, testing methodologies, and deployment considerations. Include brief code snippets to illustrate key concepts, favoring readability over brevity.
        
        - **Mathematical:** Provide a rigorous explanation with formal mathematical notation and proofs where appropriate. Present all relevant equations in LaTeX format with detailed explanations of variables and their relationships. Progressively build the mathematical foundation, starting from first principles. Explain the intuition behind complex formulae and theorems. Include derivations of key equations. Demonstrate the application of these equations to concrete examples. Connect the mathematical concepts to their practical implications in the field.
    
    - **Explanation Length:** {length_input}
    
        - **LinkedIn_post (1-2 paragraphs):** Create a concise professional summary (250-350 words) optimized for engagement on LinkedIn. Begin with an attention-grabbing opening sentence. Use 1-2 relevant hashtags and emojis strategically to enhance readability. Include 3-5 key points in a bulleted list format. End with a thought-provoking question or call to action. Maintain a conversational yet authoritative tone. Format should be skimmable with short paragraphs and liberal use of white space. Include one surprising or counterintuitive insight to drive engagement.
        
        - **Medium length (3-5 paragraphs):** Craft a balanced explanation (800-1200 words, approximately 9-minute read) following a clear narrative structure. Begin with a compelling hook and high-level overview. Follow with the problem statement and context, making the importance clear to readers. Introduce and explain key components and concepts using concrete analogies from everyday experience. Include one extended example or case study to illustrate practical applications. Use subheadings to organize content into logical sections. End with implications, future directions, and a concise conclusion that reinforces the main message.
        
        - **Long (detailed explanation):** Develop a comprehensive analysis (2000-3000 words) structured like an academic article or detailed guide. Include a formal abstract summarizing key findings. Organize content with clear section headings and subheadings including: Introduction, Background/Context, Methodology, Key Components, Theoretical Foundation, Practical Applications, Case Studies, Limitations, Future Directions, and Conclusion. Thoroughly examine all facets of the topic with appropriate depth. Include critical analysis comparing different approaches or perspectives. Use tables or comparative frameworks where appropriate to organize complex information. Cite relevant related work or inspiration sources. Conclude with a synthesis of key insights and broader implications.
    
    Specific Formatting Requirements:
    
    1. For all formats, use markdown formatting to enhance readability.
    2. For LinkedIn posts, use a single emoji at the beginning of each bullet point for visual appeal.
    3. For mathematical explanations, format all equations using proper LaTeX notation (e.g., $E = mc^2$).
    4. For code-oriented explanations, use proper code blocks with language specification.
    5. For longer formats, use appropriate subheadings to organize content logically.
    6. For all formats, bold key terms or critical insights to aid skimming.
    
    Ensure your response:
    1. Maintains a coherent narrative structure with clear progression of ideas
    2. Adapts the technical depth to match the chosen style while remaining accurate
    3. Provides appropriate context for understanding without unnecessary tangents
    4. Highlights practical implications and real-world relevance where applicable
    5. Stays within the specified length constraints while covering essential information
    6. Avoids unnecessary repetition and filler content
    7. Uses active voice and engaging language appropriate to the format
    """,
    validate_template=True
)

template.save('template.json')