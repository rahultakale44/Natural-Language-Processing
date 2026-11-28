from sklearn.feature_extraction.text import TfidfVectorizer


print("1. Enter text manually")
print("2. Read a .txt file")
choice = input("Choose option (1/2): ")

if choice == "1":
    text = input("Enter document text: ")
elif choice == "2":
    path = input("Enter file path: ").strip('"')
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
else:
    print("Invalid choice!")
    exit()


vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 3)
)
matrix = vectorizer.fit_transform([text])
terms = vectorizer.get_feature_names_out()
scores = matrix.toarray()[0]

ranked = sorted(zip(terms, scores),
                key=lambda x: x[1], reverse=True)

print("\n--- TF-IDF Results ---")
for i, (term, score) in enumerate(ranked[:15], 1):
    print(f"{i}. {term}: {score:.4f}")


compare = input("\nCompare with KeyBERT? (y/n): ").lower()

if compare == "y":
    from keybert import KeyBERT
    model = KeyBERT("all-MiniLM-L6-v2")
    results = model.extract_keywords(
        text, keyphrase_ngram_range=(1, 3),
        stop_words="english", top_n=15
    )
    print("\n--- KeyBERT Results ---")
    for i, (phrase, score) in enumerate(results, 1):
        print(f"{i}. {phrase}: {score:.4f}")


save = input("\nSave TF-IDF results to CSV? (y/n): ").lower()
if save == "y":
    import csv
    with open("keyword_results.csv", "w", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Rank", "Keyphrase", "TF-IDF Score"])
        writer.writerows(
            (i, term, round(score, 4))
            for i, (term, score) in enumerate(ranked[:15], 1)
        )
    print("Results saved to keyword_results.csv")
