import os
import json
import base64
from typing import Dict
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from langchain.agents import AgentExecutor, create_react_agent
from langchain.tools import tool
from langchain_aws import ChatBedrock
from langchain_aws.retrievers import AmazonKnowledgeBasesRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain import hub

import boto3

load_dotenv()

KNOWLEDGE_BASE_ID = os.getenv("KNOWLEDGE_BASE_ID")
AWS_REGION = os.getenv("AWS_REGION")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")

if not all([KNOWLEDGE_BASE_ID, AWS_REGION, S3_BUCKET_NAME]):
    raise ValueError("One or more required environment variables are missing.")

bedrock_runtime = boto3.client("bedrock-runtime", region_name=AWS_REGION)
s3_client = boto3.client("s3", region_name=AWS_REGION)

llm = ChatBedrock(
    model_id="amazon.nova-pro-v1:0", 
    client=bedrock_runtime,
    model_kwargs={"temperature": 0.3, "maxTokenCount": 512}, 
)

# --- 2. Define Agent Tools ---

@tool
def query_study_material(query: str) -> Dict:
    """
    Use this tool to answer general questions or explain topics.
    It retrieves information from a knowledge base and can find relevant text, IMAGES, and resource metadata.
    """
    print(f"--- Calling Study Material Tool with query: {query} ---")

    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id=KNOWLEDGE_BASE_ID,
        retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 4}},
    )
    retrieved_docs = retriever.invoke(query)

    resources = []
    image_url = None

    for doc in retrieved_docs:
        loc = doc.metadata.get("location", {})

        s3_loc = loc.get("s3Location")
        if s3_loc and "bucket" in s3_loc and "key" in s3_loc:
            bucket = s3_loc["bucket"]
            key = s3_loc["key"]
            presigned = s3_client.generate_presigned_url(
                "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600
            )
            if not image_url:
                image_url = presigned
            loc["presignedUrl"] = presigned

        s3_uri = loc.get("s3Uri")
        if s3_uri and s3_uri.startswith("s3://"):
            parts = s3_uri.replace("s3://", "").split("/", 1)
            if len(parts) == 2:
                bucket, key = parts
                presigned = s3_client.generate_presigned_url(
                    "get_object", Params={"Bucket": bucket, "Key": key}, ExpiresIn=3600
                )
                if not image_url:
                    image_url = presigned
                loc["presignedUrl"] = presigned

        resources.append({
            "content": doc.page_content,
            "metadata": doc.metadata,
        })

    text_context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    prompt_template = PromptTemplate(
        template=(
            "Answer the user's question based on the following context.\n\n"
            "Context:\n{context}\n\nQuestion: {question}"
        ),
        input_variables=["context", "question"],
    )

    rag_chain = prompt_template | llm | StrOutputParser()
    text_response = rag_chain.invoke({"context": text_context, "question": query})

    return {
        "agent": "study_material",
        "response": {
            "text": text_response,
            "imageUrl": image_url,
            "resources": resources,   
        },
    }


@tool
def create_quiz(subject: str) -> Dict:
    """Use this tool when a user asks for a quiz, test, or questions on a specific subject using RAG from the knowledge base.
    It also returns the source resources used to build the quiz."""
    print(f"--- Calling Quiz Tool with subject: {subject} ---")
    from langchain_core.output_parsers import JsonOutputParser

    # 🔹 Step 1: Retrieve knowledge base docs
    retriever = AmazonKnowledgeBasesRetriever(
        knowledge_base_id=KNOWLEDGE_BASE_ID,
        retrieval_config={"vectorSearchConfiguration": {"numberOfResults": 4}},
    )
    retrieved_docs = retriever.invoke(subject)

    if not retrieved_docs:
        return {
            "agent": "quiz_creator",
            "response": {"error": "No study material found in knowledge base for this subject."},
        }

    # Collect text context and resource info
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])
    sources = []
    for doc in retrieved_docs:
        loc = doc.metadata.get("location", {})

        # Try different location structures
        if "s3Location" in loc:
            sources.append(f"s3://{loc['s3Location'].get('bucket')}/{loc['s3Location'].get('key')}")
        elif "s3Uri" in loc:
            sources.append(loc["s3Uri"])
        elif "url" in loc:
            sources.append(loc["url"])
        else:
            sources.append(doc.metadata.get("source", "Unknown source"))

    # 🔹 Step 2: Build quiz prompt with context
    parser = JsonOutputParser()
    prompt = PromptTemplate(
        template=(
            "You are a helpful quiz generator.\n\n"
            "Study Material:\n{context}\n\n"
            "Task: Create a 3-question multiple-choice quiz strictly based on the study material above "
            "about the subject: {subject}.\n\n"
            "Rules:\n"
            "- Each question must have 4 options (A–D).\n"
            "- Clearly indicate the correct answer.\n"
            "- Return ONLY a valid JSON object.\n\n"
            "{format_instructions}"
        ),
        input_variables=["context", "subject"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )

    quiz_chain = prompt | llm | parser
    response = quiz_chain.invoke({"context": context, "subject": subject})

    return {
        "agent": "quiz_creator",
        "response": {
            "quiz": response,
            "sources": sources,   
        },
    }





@tool
def generate_image(prompt: str) -> Dict:
    """Use this tool when a user asks for a NEW diagram, picture, or image of something."""
    print(f"--- Calling Image Tool with prompt: {prompt} ---")
    full_prompt = f"Educational diagram, {prompt}. Clean, simple, high quality."

    request_body = json.dumps({
        "text_prompts": [{"text": full_prompt}],
        "cfg_scale": 10,
        "steps": 50,
    })
    response = bedrock_runtime.invoke_model(
        body=request_body, modelId="stability.stable-diffusion-xl-v1"
    )
    response_body = json.loads(response.get("body").read())
    base64_image = response_body.get("artifacts")[0].get("base64")

    return {"agent": "image_generator", "response": base64_image}


# --- 3. Create the Agent and Agent Executor ---
tools = [query_study_material, create_quiz, generate_image]
agent_prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, agent_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)


# --- 4. FastAPI Application ---
app = FastAPI()

class OrchestratorRequest(BaseModel):
    query: str

@app.post("/api/orchestrator")
async def handle_orchestration(request: OrchestratorRequest):
    try:
        response = agent_executor.invoke({"input": request.query})
        return {"success": True, "output": response["output"]}
    except Exception as e:
        print(f"An error occurred: {e}")  # ✅ log error for debugging
        raise HTTPException(status_code=500, detail=str(e))
