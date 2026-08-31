import ir_datasets
from pyserini.index.lucene import LuceneIndexer

from pathlib import Path

BATCH_SIZE = 2000

def get_folder_size(path):
    return sum(
        f.stat().st_size
        for f in Path(path).rglob("*")
        if f.is_file()
    )

def buildLucene(name : str):
    dataset = ir_datasets.load(f"beir/{name}")

    indName = f"indexes/{name}"

    indexer = LuceneIndexer(args=["-index", indName, "-storeDocvectors"], threads=8)

    curr = dataset.docs_iter()

    for i in range(0, dataset.docs_count(), BATCH_SIZE):
        doc_batch = []
        for j in range(0, min(BATCH_SIZE, dataset.docs_count() - i)):
            doc = next(curr)
            doc_batch.append({
                "id": str(doc.doc_id),
                "contents": doc.title + "\n" + doc.text
            })
        indexer.add_batch_dict(doc_batch)

    indexer.close()

    return indName