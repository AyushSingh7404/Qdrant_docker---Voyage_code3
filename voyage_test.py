import voyageai
voyageai.api_key = "dummy key here"  # Replace with your key
vo = voyageai.Client()
result = vo.embed(
    texts=["Hello world"],
    model="voyage-code-3",
    input_type="document"
)
print(result.embeddings[0][:5])  # Print first 5 numbers