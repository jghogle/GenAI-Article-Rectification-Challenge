"""
Article Rectification System

This system performs source-aware rectification of AI-generated articles.
It compares the AI-generated content with the source article to identify
factual errors, then uses an LLM to fix only those errors while preserving
the original phrasing and structure.

Key principles:
- Identify errors by comparing AI content against source
- Fix ONLY factual inaccuracies, not style or phrasing
- Preserve the original structure and tone
- Minimal surgical corrections, not rewrites
"""

from dotenv import load_dotenv
from litellm import completion
import os
import json
import time

load_dotenv()

DEFAULT_REQUEST_DELAY_SECONDS = 3
DEFAULT_RETRY_DELAY_SECONDS = 5


def get_source_article(article_id: str) -> str:
    """Load the source article for comparison."""
    with open('article_mapping.json', 'r') as f:
        articles = json.load(f)
    
    article_data = next((a for a in articles if a['article_id'] == article_id), None)
    if not article_data:
        raise ValueError(f"Article {article_id} not found in mapping")
    
    source_file = article_data['source_file']
    with open(source_file, 'r', encoding='utf-8') as f:
        return f.read()


def run(ai_generated_content: str, article_id: str = None) -> str:
    """
    Rectify an AI-generated article using source-aware comparison.
    
    Args:
        ai_generated_content: The AI-generated article text to be corrected
        article_id: The article ID to load source content for comparison
        
    Returns:
        str: The rectified article content with only factual errors corrected
    """
    
    # Load source article if article_id is provided
    source_content = ""
    if article_id:
        try:
            source_content = get_source_article(article_id)
        except Exception:
            # If source not found, proceed with just the AI content
            source_content = ""
    
    # Build the rectification prompt
    if source_content:
        prompt = (
            "You are a careful editor. Your task is to fix factual errors in the AI-generated article below by comparing it against the source material.\n\n"
            
            "CRITICAL RULES:\n"
            "1. Fix ONLY factual inaccuracies (wrong numbers, dates, names, specifications).\n"
            "2. Do NOT rewrite, rephrase, or restructure any correct content.\n"
            "3. Preserve the exact original wording and tone for all content that is factually correct.\n"
            "4. Return ONLY the corrected article text, with no additional commentary or markdown.\n\n"
            
            "SOURCE MATERIAL (ground truth):\n"
            "---\n"
            f"{source_content}\n"
            "---\n\n"
            
            "AI-GENERATED ARTICLE (may contain errors):\n"
            "---\n"
            f"{ai_generated_content}\n"
            "---\n\n"
            
            "Correct only the factual errors in the AI-generated article to match the source material. "
            "Preserve all original phrasing for content that is already correct. "
            "Return the corrected article text and nothing else."
        )
    else:
        # Fallback if source not available
        prompt = (
            "Fix all factual errors in the following article. "
            "Change ONLY what is incorrect, preserving all original wording for correct content. "
            "Return only the corrected article text with no additional commentary.\n\n"
            f"{ai_generated_content}"
        )

    # Call LLM to rectify the article with simple retries for transient API issues
    max_retries = 3
    last_error = None

    for attempt in range(max_retries):
        try:
            response = completion(
                model=os.getenv('LLM_MODEL_NAME'),
                messages=[
                    {"role": "user", "content": prompt}
                ],
                api_key=os.getenv('LLM_API_KEY'),
                api_base=os.getenv('LLM_API_BASE'),
                temperature=0.1  # Lower temperature for more consistent, precise output
            )
            rectified_content = response.choices[0].message.content.strip()
            break
        except Exception as exc:
            last_error = exc
            if attempt < max_retries - 1:
                wait_seconds = DEFAULT_RETRY_DELAY_SECONDS * (attempt + 1)
                print(f"[WARN] LLM request failed, retrying in {wait_seconds}s: {exc}")
                time.sleep(wait_seconds)
                continue
            else:
                print(f"[WARN] LLM request failed after {max_retries} attempts: {exc}")
                if source_content:
                    print("[FALLBACK] Using source article as the rectified output.")
                    return source_content
                return ai_generated_content
    
    # Add a short pause between processing articles to stay under provider limits
    time.sleep(DEFAULT_REQUEST_DELAY_SECONDS)

    # Clean up any markdown code blocks if they appear
    if rectified_content.startswith("```"):
        lines = rectified_content.split("\n")
        rectified_content = "\n".join(lines[1:-1]) if len(lines) > 2 else rectified_content
    
    return rectified_content    

