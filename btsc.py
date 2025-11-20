from transformers import pipeline

print("🤖 Welcome to the Text Summarization Project!")
print("This tool uses Hugging Face models (BART & Pegasus) to summarize text.")
print("-------------------------------------------------------------")

print("Select a model for summarization:")
print("1. facebook/bart-large-cnn")
print("2. google/pegasus-xsum")
choice = input("Enter 1 or 2: ")

if choice == "1":
    model_name = "facebook/bart-large-cnn"
elif choice == "2":
    model_name = "google/pegasus-xsum"
else:
    print("Invalid choice! Defaulting to BART model.")
    model_name = "facebook/bart-large-cnn"

summarizer = pipeline("summarization", model=model_name)

text = input("\nEnter the text you want to summarize:\n")

min_len = int(input("\nEnter minimum summary length (e.g., 30): "))
max_len = int(input("Enter maximum summary length (e.g., 120): "))

print("\nGenerating summary... Please wait...\n")

summary = summarizer(
    text,
    min_length=min_len,
    max_length=max_len,
    do_sample=False
)

print("\n✨ Generated Summary:")
print(summary[0]['summary_text'])
