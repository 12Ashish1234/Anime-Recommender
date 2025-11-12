from langchain_text_splitters import CharacterTextSplitter
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_huggingface import HuggingFaceEmbeddings

from dotenv import load_dotenv

load_dotenv()


class VectoreStoreBuilder:
    def __init__(self, csv_path: str, persist_directory: str = "chroma_db"):
        self.csv_path = csv_path
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Build and save the vector store using the CSV data
    def build_and_save_vectorstore(self):
        loader = CSVLoader(
            file_path=self.csv_path, encoding="utf-8", metadata_columns=[]
        )

        data = loader.load()
        splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        texts = splitter.split_documents(data)

        db = Chroma.from_documents(
            texts, self.embeddings, persist_directory=self.persist_directory
        )
        db.persist()
        print(f"Vector store created and saved to {self.persist_directory}")

    # Load the existing vector store from the persist directory
    def load_vectorstore(self):
        db = Chroma(
            persist_directory=self.persist_directory, embedding_function=self.embeddings
        )
        return db
