import llm_helper

def test_llm():
    print("Testing LLM formatting with gemma3:4b...")
    dummy_text = "Th1s is a t3st messag3 w1th some err0rs."
    print(f"Input text: {dummy_text}")
    
    formatted = llm_helper.format_text(dummy_text)
    print(f"\nFormatted output:\n{formatted}")

if __name__ == "__main__":
    test_llm()
