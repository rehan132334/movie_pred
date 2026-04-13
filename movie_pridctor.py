import pandas as pd
import numpy as np
import ast
movies=pd.read_csv(r"C:\Users\tmdb_5000_movies.csv")
credits=pd.read_csv(r"C:\Users\tmdb_5000_credits.csv")

movies=movies.merge(credits,left_on='title',right_on='title')
feture_movies=movies[['movie_id','title','overview','genres','keywords','cast','crew','production_companies']]

def convert(obj):
    l=[]
    for i in ast.literal_eval(obj):
        l.append(i['name'])
    return l
feture_movies['genres']=feture_movies['genres'].apply(convert)
feture_movies['keywords']=feture_movies['keywords'].apply(convert)
feture_movies['cast']=feture_movies['cast'].apply(lambda x:[i["name"] for i in ast.literal_eval(x)][:3])
feture_movies['production_companies']=feture_movies['production_companies'].apply(lambda x:[i["name"] for i in ast.literal_eval(x)][:3])
feture_movies['director']=feture_movies['crew'].apply(lambda x:[i["name"] for i in ast.literal_eval(x) if i["job"]=="Director"])

feture_movies['tags']=feture_movies['genres']+feture_movies['keywords']+feture_movies['cast']+feture_movies['production_companies']+feture_movies['director']
feture_movies['tags']=feture_movies['tags'].apply(lambda x:" ".join(x))



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
tfidf=TfidfVectorizer(stop_words='english')
feture_movies['tags']=feture_movies['tags'].fillna('')
tfidf_matrix=tfidf.fit_transform(feture_movies['tags'])
similaritys=cosine_similarity(tfidf_matrix,tfidf_matrix)


def recomend(movie,similaritys=similaritys):
    index=np.where(feture_movies['title']==movie)[0][0]
    print(index)
    distances=similaritys[index]
    print(distances)
    movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
    for i in movies_list:
        print(feture_movies.iloc[i[0]].title)
recomend('The Dark Knight Rises')