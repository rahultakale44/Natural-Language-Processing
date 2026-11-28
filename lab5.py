

import spacy
import nltk
import pandas as pd
import matplotlib.pyplot as plt

from nltk.stem import PorterStemmer
from collections import Counter




nlp = spacy.load("en_core_web_sm")




text = """
Natural Language Processing is transforming modern technology.
Machine learning and artificial intelligence are changing the world.
Researchers are developing intelligent systems for automation.
"""



doc = nlp(text)



stemmer = PorterStemmer()




words = []
stems = []
lemmas = []


for token in doc:

    if not token.is_space and not token.is_punct:

        words.append(token.text)

        stems.append(
            stemmer.stem(token.text)
        )

        lemmas.append(
            token.lemma_
        )



word_stem_lemma = pd.DataFrame({

    "Word": words,
    "Stem": stems,
    "Lemma": lemmas

})


print("\n" + "=" * 80)
print("WORD, STEM AND LEMMA")
print("=" * 80)

print(
    word_stem_lemma.to_string(index=True)
)




pos_data = []


for token in doc:

    
    if not token.is_space:

        pos_data.append({

            "Word": token.text,

            "POS Tag": token.tag_

        })



pos_df = pd.DataFrame(pos_data)



print("\n" + "=" * 80)
print("PART OF SPEECH TAGGING")
print("=" * 80)

print(
    pos_df.to_string(index=True)
)





word_tokens = [

    token.text

    for token in doc

    if not token.is_space
]



word_frequency = Counter(word_tokens)



frequency_df = pd.DataFrame(

    word_frequency.items(),

    columns=[
        "Word",
        "Frequency"
    ]

)



frequency_df = frequency_df.sort_values(

    by="Frequency",

    ascending=False

)



print("\n" + "=" * 80)
print("WORD FREQUENCY")
print("=" * 80)

print(
    frequency_df.to_string(index=False)
)





pos_frequency = Counter(

    token.tag_

    for token in doc

    if not token.is_space
    and not token.is_punct

)



pos_frequency_df = pd.DataFrame(

    pos_frequency.items(),

    columns=[
        "POS Tag",
        "Frequency"
    ]

)



pos_frequency_df = pos_frequency_df.sort_values(

    by="Frequency",

    ascending=False

)



print("\n" + "=" * 80)
print("POS TAG FREQUENCY")
print("=" * 80)

print(
    pos_frequency_df.to_string(index=False)
)




pos_words = {}


for token in doc:

    
    if not token.is_space and not token.is_punct:

        tag = token.tag_


        
        if tag not in pos_words:

            pos_words[tag] = []


        
        pos_words[tag].append(token.text)



for tag in pos_words:

    pos_words[tag] = list(
        dict.fromkeys(
            pos_words[tag]
        )
    )



print("\n" + "=" * 80)
print("LEXICAL WORDS GROUPED BY POS TAG")
print("=" * 80)


for tag in pos_frequency_df["POS Tag"]:

    if tag in pos_words:

        words_for_tag = ", ".join(
            pos_words[tag]
        )

        print(
            f"{tag:<6} : {words_for_tag}"
        )




graph_data = []


for tag in pos_frequency_df["POS Tag"]:

    if tag in pos_words:

        
        frequency = len([

            token

            for token in doc

            if not token.is_space
            and not token.is_punct
            and token.tag_ == tag

        ])

        
        words_for_tag = pos_words[tag]

        graph_data.append({

            "POS": tag,

            "Frequency": frequency,

            "Words": words_for_tag

        })


graph_df = pd.DataFrame(graph_data)




plt.figure(
    figsize=(20, 12)
)



bars = plt.bar(

    graph_df["POS"],

    graph_df["Frequency"]

)



plt.title(

    "POS Tag Frequency Distribution with Lexical Words",

    fontsize=18,

    pad=20

)


plt.xlabel(

    "POS Tags and Lexical Words",

    fontsize=13

)


plt.ylabel(

    "Frequency",

    fontsize=13

)




for bar in bars:

    height = bar.get_height()

    plt.text(

        bar.get_x()
        + bar.get_width() / 2,

        height + 0.1,

        str(int(height)),

        ha="center",

        va="bottom",

        fontsize=11

    )




labels = []


for _, row in graph_df.iterrows():

    pos = row["POS"]

    words_for_tag = row["Words"]


    
    word_text = "\n".join(words_for_tag)


  
    label = (

        pos
        + "\n"
        + word_text

    )


    labels.append(label)



plt.xticks(

    range(len(labels)),

    labels,

    rotation=0,

    fontsize=10

)




plt.subplots_adjust(

    bottom=0.35,

    top=0.90,

    left=0.06,

    right=0.98

)



plt.show()



morph_data = []


for token in doc:

    
    if not token.is_space:

       

        tense = ", ".join(

            token.morph.get("Tense")

        )


       

        number = ", ".join(

            token.morph.get("Number")

        )




        person = ", ".join(

            token.morph.get("Person")

        )




        if tense == "":
            tense = "-"


        if number == "":
            number = "-"


        if person == "":
            person = "-"




        morph_data.append({

            "Word": token.text,

            "Lemma": token.lemma_,

            "POS": token.pos_,

            "Tag": token.tag_,

            "Tense": tense,

            "Number": number,

            "Person": person

        })



morph_df = pd.DataFrame(
    morph_data
)



print("\n" + "=" * 100)
print("MORPHOLOGICAL ANALYSIS")
print("=" * 100)

print(
    morph_df.to_string(index=True)
)