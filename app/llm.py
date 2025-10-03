import requests



def call_llm(prompt):
    try:
        r = requests.post(
            "http://localhost:1234/v1/completions",
            json={
                "model": "openai/gpt-oss-20b",
                "prompt": prompt,
                "max_tokens": 300,
                "temperature": 0.7
            },
            timeout=30
        )
        
        if r.status_code == 200:
            data = r.json()
            response = data["choices"][0]["text"].strip()
            response = response.split("<|message|>")[-1].strip()
            return response
        else:
            return f"Error: {r.status_code} - {r.text}"
    
    except Exception as e:
        return f"Error: {str(e)}"