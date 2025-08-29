import gensim
from gensim import corpora
from gensim.utils import simple_preprocess


text2 = ["Hiii, I am Shivani Ravindra Jagtap "
         "From Bhaur Tal.vaijapur"
        ]


tokens2 = [[item for item in line.split()] for line in text2]


g_dict2 = corpora.Dictionary(tokens2)

print("-- Basic Tokenization --")
print("The dictionary has:", len(g_dict2), "tokens\n")
print("Token2ID mapping:", g_dict2.token2id, "\n")


g_bow2 = [g_dict2.doc2bow(token, allow_update=True) for token in tokens2]
print("Bag of Words:", g_bow2, "\n")


text3 = ["Hiii, I am Shivani Ravindra Jagtap "
         "From Bhaur Tal.vaijapur"]

g_dict3 = corpora.Dictionary([simple_preprocess(line) for line in text3])


g_bow3 = [g_dict3.doc2bow(simple_preprocess(line)) for line in text3]

print("-- With Gensim simple_preprocess --")
print("Dictionary :")
for item in g_bow3:
    print([[g_dict3[id], freq] for id, freq in item])