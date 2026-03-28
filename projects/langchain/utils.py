# utils.py
# Utility functions for web scraping and text-to-speech

import trafilatura
from gtts import gTTS
import io

def scrape_url(url):
    """
    Scrape the main content from a given URL.
    
    Args:
        url (str): The URL to scrape.
    
    Returns:
        str: The extracted text content, or an error message if scraping fails.
    """
    try:
        # Download and extract the main content from the URL
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return "Error: Could not fetch the URL. Please check the link and try again."
        
        text = trafilatura.extract(downloaded)
        if text:
            return text.strip()
        else:
            return "Error: No content could be extracted from the URL."
    except Exception as e:
        return f"Error: An unexpected issue occurred while scraping the URL: {str(e)}"
    
if __name__ == "__main__":
    test_url = "https://techcrunch.com/2025/03/21/meta-settles-u-k-right-to-object-to-ad-tracking-lawsuit-by-agreeing-not-to-track-plaintiff/"
    content = scrape_url(test_url)
    print(content)
    
def text_to_audio_stream(text, lang='en'):
    """
    Convert a given text to an in-memory audio stream using gTTS.
    
    Args:
        text (str): The text to convert to audio.
        lang (str): Language for the text-to-speech conversion (default is 'en').
        
    Returns:
        io.BytesIO: A BytesIO object containing the audio data.
    """
    try:
        tts = gTTS(text=text, lang=lang)
        audio_fp = io.BytesIO()
        # Write the audio content to the BytesIO object
        tts.write_to_fp(audio_fp)
        audio_fp.seek(0)  # Reset pointer to the start
        return audio_fp
    except Exception as e:
        return f"Error: Unable to generate audio due to: {str(e)}"


if __name__ == "__main__":
    # Test web scraping
    test_url = "https://techcrunch.com/2025/03/21/meta-settles-u-k-right-to-object-to-ad-tracking-lawsuit-by-agreeing-not-to-track-plaintiff/ "
    content = scrape_url(test_url)
    print("Scraped Content:\n", content)
    
    # Test text-to-audio conversion
    sample_text = "Hello, this is a test of the text-to-speech functionality."
    audio_file = text_to_audio_stream(sample_text)
    if "Error:" not in audio_file:
        print("Audio saved as:", audio_file)
    else:
        print(audio_file)