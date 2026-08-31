import ir_datasets
from pyserini.index.lucene import LuceneIndexer

def buildLucene(name : str):
    dataset = ir_datasets.load(f"beir/{name}")

    indexer = LuceneIndexer(f"indexes/{name}", threads=8)

    for doc in dataset.docs_iter():
        indexer.add_doc_dict({
            "id": str(doc.doc_id),
            "contents": doc.title + "\n" + doc.text
        })

    indexer.close()

    return indexer