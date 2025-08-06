import streamlit as st
import requests
import json
import time
from typing import List, Dict, Any, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# =============================================================================
# SIMPLIFIED CONFIGURATION
# =============================================================================

class Config:
    # Perplexity API Configuration
    PERPLEXITY_API_KEY: str = "Your_api_key"
    PERPLEXITY_API_URL: str = "https://api.perplexity.ai/chat/completions"

# =============================================================================
# TEST PERPLEXITY API FIRST
# =============================================================================

def test_perplexity_api():
    """Test basic Perplexity API functionality"""
    st.subheader("🧪 API Test Results")
    
    headers = {
        "Authorization": f"Bearer {Config.PERPLEXITY_API_KEY}",
        "Content-Type": "application/json",
    }
    
    # Simple test data
    test_data = {
        "model": "sonar-reasoning",
        "messages": [
            {"role": "user", "content": "Hello, can you help me?"}
        ],
        "max_tokens": 100,
        "temperature": 0.3
    }
    
    try:
        st.write("📡 Testing Perplexity API connection...")
        response = requests.post(Config.PERPLEXITY_API_URL, json=test_data, headers=headers, timeout=10)
        
        st.write(f"🔍 Status Code: {response.status_code}")
        st.write(f"📋 Response Headers: {dict(response.headers)}")
        
        if response.status_code == 200:
            result = response.json()
            st.write(f"✅ API Success! Response keys: {list(result.keys())}")
            if 'choices' in result and result['choices']:
                content = result['choices'][0]['message']['content']
                st.write(f"💬 Test Response: {content}")
                return True, content
            else:
                st.error("❌ No choices in response")
                st.write(f"Full response: {result}")
                return False, "No choices in response"
        else:
            st.error(f"❌ API Error: {response.status_code}")
            st.write(f"Error details: {response.text}")
            return False, f"HTTP {response.status_code}: {response.text}"
            
    except Exception as e:
        st.error(f"❌ Exception: {str(e)}")
        return False, str(e)

# =============================================================================
# SIMPLE RAG SYSTEM
# =============================================================================

class SimpleRAG:
    def __init__(self):
        self.employees = [
            {
                "name": "Dr. Sarah Chen",
                "title": "Senior ML Engineer", 
                "skills": ["Python", "TensorFlow", "Healthcare AI"],
                "experience": "6 years",
                "projects": "Medical imaging, COVID detection",
                "location": "San Francisco"
            },
            {
                "name": "Michael Rodriguez", 
                "title": "Data Scientist",
                "skills": ["Python", "Healthcare Analytics", "HIPAA"],
                "experience": "4 years", 
                "projects": "Patient risk prediction, EHR processing",
                "location": "Austin"
            },
            {
                "name": "Emily Watson",
                "title": "Full Stack Developer",
                "skills": ["React", "Node.js", "Healthcare IT"],
                "experience": "5 years",
                "projects": "Patient portal, telemedicine platform", 
                "location": "Seattle"
            }
        ]
    
    def simple_search(self, query: str) -> str:
        """Simple keyword-based search"""
        query_lower = query.lower()
        matches = []
        
        for emp in self.employees:
            score = 0
            # Check skills
            for skill in emp["skills"]:
                if skill.lower() in query_lower:
                    score += 2
            
            # Check title and projects
            if any(word in emp["title"].lower() for word in query_lower.split()):
                score += 1
            if any(word in emp["projects"].lower() for word in query_lower.split()):
                score += 1
                
            if score > 0:
                matches.append((emp, score))
        
        # Sort by score
        matches.sort(key=lambda x: x[1], reverse=True)
        
        if not matches:
            return "No employees found matching your criteria."
        
        # Format results
        result = f"Found {len(matches)} matching employees:\n\n"
        for emp, score in matches[:3]:
            result += f"**{emp['name']}** - {emp['title']}\n"
            result += f"Skills: {', '.join(emp['skills'])}\n"
            result += f"Experience: {emp['experience']}\n"
            result += f"Projects: {emp['projects']}\n"
            result += f"Location: {emp['location']}\n\n"
        
        return result

def make_perplexity_call(prompt: str, context: str = "") -> str:
    """Make a direct Perplexity API call with debugging"""
    
    headers = {
        "Authorization": f"Bearer {Config.PERPLEXITY_API_KEY}",
        "Content-Type": "application/json",
    }
    
    full_prompt = f"{context}\n\nUser question: {prompt}" if context else prompt
    
    data = {
        "model": "sonar-reasoning",
        "messages": [
            {
                "role": "system", 
                "content": "You are a helpful HR assistant. Provide clear, professional responses about employee recommendations."
            },
            {
                "role": "user", 
                "content": full_prompt
            }
        ],
        "max_tokens": 500,
        "temperature": 0.3
    }
    
    try:
        st.write("🔄 Making Perplexity API call...")
        response = requests.post(Config.PERPLEXITY_API_URL, json=data, headers=headers, timeout=15)
        
        st.write(f"📊 Response status: {response.status_code}")
        
        if response.status_code == 200:
            result = response.json()
            if 'choices' in result and result['choices']:
                content = result['choices'][0]['message']['content']
                st.write("✅ Got response from Perplexity!")
                return content
            else:
                st.error("❌ No content in API response")
                return "Sorry, I received an empty response from the AI service."
        else:
            st.error(f"❌ API Error: {response.status_code} - {response.text}")
            return f"API Error: {response.status_code}"
            
    except requests.exceptions.Timeout:
        st.error("⏰ Request timed out")
        return "Request timed out. Please try again."
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return f"Error: {str(e)}"

# =============================================================================
# STREAMLIT APP
# =============================================================================

def main():
    st.set_page_config(
        page_title="HR RAG Debug",
        page_icon="🔧",
        layout="wide"
    )
    
    st.title("🔧 HR RAG Chatbot - Debug Mode")
    st.markdown("**Let's get this working step by step!**")
    
    # Step 1: Test API
    with st.expander("🧪 Step 1: Test Perplexity API", expanded=True):
        if st.button("Test API Connection"):
            success, response = test_perplexity_api()
            if success:
                st.success("✅ API is working!")
            else:
                st.error("❌ API test failed")
                st.stop()
    
    # Step 2: Initialize RAG
    st.subheader("🔍 Step 2: Simple Employee Search")
    rag = SimpleRAG()
    
    # Show available employees
    with st.expander("👥 Available Employees"):
        for emp in rag.employees:
            st.write(f"**{emp['name']}** - {emp['title']}")
            st.write(f"Skills: {', '.join(emp['skills'])}")
            st.write("---")
    
    # Step 3: Chat Interface
    st.subheader("💬 Step 3: Chat with Debug Info")
    
    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Sample queries
    st.write("**Quick Test Queries:**")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Find Python developers"):
            st.session_state.test_query = "Find Python developers"
    
    with col2:
        if st.button("Healthcare experience"):
            st.session_state.test_query = "Who has healthcare experience?"
    
    with col3:
        if st.button("ML engineers"):
            st.session_state.test_query = "Find machine learning engineers"
    
    # Handle test query
    if hasattr(st.session_state, 'test_query'):
        query = st.session_state.test_query
        del st.session_state.test_query
        
        st.write(f"**Testing Query:** {query}")
        
        # Step 1: Simple search
        st.write("🔍 **Step 1: Simple keyword search**")
        search_results = rag.simple_search(query)
        st.write(search_results)
        
        # Step 2: Try Perplexity API
        st.write("🤖 **Step 2: Enhanced response with Perplexity**")
        context = f"Employee search results:\n{search_results}"
        ai_response = make_perplexity_call(query, context)
        st.write(ai_response)
        
        # Add to chat history
        st.session_state.messages.append({"role": "user", "content": query})
        st.session_state.messages.append({"role": "assistant", "content": ai_response})
    
    # Display chat history
    if st.session_state.messages:
        st.subheader("💭 Chat History")
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
    
    # Manual input
    if prompt := st.chat_input("Type your question here..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.write(prompt)
        
        with st.chat_message("assistant"):
            # Simple search first
            search_results = rag.simple_search(prompt)
            
            # Try AI enhancement
            context = f"Employee search results:\n{search_results}"
            ai_response = make_perplexity_call(prompt, context)
            
            st.write(ai_response)
        
        st.session_state.messages.append({"role": "assistant", "content": ai_response})
    
    # Clear button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

if __name__ == "__main__":
    main()
