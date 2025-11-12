# This pipeline is for using existing vector store

from src.vector_store import VectoreStoreBuilder
from src.recommender import AnimeRecommender
from config.config import GROQ_API_KEY, MODEL_NAME
from utils.logger import get_logger
from utils.custom_exception import CustomException

logger = get_logger(__name__)

class AnimeRecommendationPipeline:
    def __init__(self, persist_directory="chroma_db"):
        try:
            logger.info("Initializing Recommendation Pipeline...")

            vector_builder = VectoreStoreBuilder(csv_path="", persist_directory=persist_directory)
            # if vectorstore already exists, load it; otherwise, build it
            retriever = vector_builder.load_vectorstore().as_retriever()
            
            self.recommender = AnimeRecommender(retriever,GROQ_API_KEY, MODEL_NAME)

            logger.info("Recommendation Pipeline initialized successfully.")
        except Exception as e:
            logger.error("Error initializing Recommendation Pipeline.")
            raise CustomException(e)
    
    def get_anime_recommendations(self, user_query: str) -> str:
        try:
            logger.info(f"Received a query {user_query}")
            recommendation = self.recommender.get_recommendations(query=user_query)
            logger.info("Recommendations generated successfully...")
            
            return recommendation
        except Exception as e:
            logger.error(f"Failed to get recommendations {str(e)}")
            raise CustomException(e)
