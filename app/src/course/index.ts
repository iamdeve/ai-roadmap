import type { ActorSpec } from '../engine';
import { lesson as calculus } from './lessons/calculus';
import { lesson as dataStructuresAlgorithms } from './lessons/data-structures-algorithms';
import { lesson as gitGithub } from './lessons/git-github';
import { lesson as linuxCommandLine } from './lessons/linux-command-line';
import { lesson as objectOrientedProgramming } from './lessons/object-oriented-programming';
import { lesson as discreteMathematics } from './lessons/discrete-mathematics';
import { lesson as linearAlgebra } from './lessons/linear-algebra';
import { lesson as optimization } from './lessons/optimization';
import { lesson as probabilityStatistics } from './lessons/probability-statistics';
import { lesson as python } from './lessons/python';
import { lesson as sql } from './lessons/sql';
import { lesson as numpy } from './lessons/numpy';
import { lesson as pandas } from './lessons/pandas';
import { lesson as matplotlib } from './lessons/matplotlib';
import { lesson as scikitLearn } from './lessons/scikit-learn';
import { lesson as jupyterNotebook } from './lessons/jupyter-notebook';
import { lesson as pythonApis } from './lessons/python-apis';
import { lesson as dataCollection } from './lessons/data-collection';
import { lesson as dataCleaning } from './lessons/data-cleaning';
import { lesson as dataPreprocessing } from './lessons/data-preprocessing';
import { lesson as etlEltPipelines } from './lessons/etl-elt-pipelines';
import { lesson as dataWarehousing } from './lessons/data-warehousing';
import { lesson as featureEngineering } from './lessons/feature-engineering';
import { lesson as supervisedLearning } from './lessons/supervised-learning';
import { lesson as unsupervisedLearning } from './lessons/unsupervised-learning';
import { lesson as reinforcementLearning } from './lessons/reinforcement-learning';
import { lesson as regressionClassification } from './lessons/regression-classification';
import { lesson as clustering } from './lessons/clustering';
import { lesson as modelEvaluation } from './lessons/model-evaluation';
import { lesson as hyperparameterTuning } from './lessons/hyperparameter-tuning';
import { lesson as neuralNetworks } from './lessons/neural-networks';
import { lesson as cnns } from './lessons/cnns';
import { lesson as rnnsLstms } from './lessons/rnns-lstms';
import { lesson as transformers } from './lessons/transformers';
import { lesson as pytorch } from './lessons/pytorch';
import { lesson as tensorflow } from './lessons/tensorflow';
import { lesson as gpuComputing } from './lessons/gpu-computing';
import { lesson as tokenization } from './lessons/tokenization';
import { lesson as wordEmbeddings } from './lessons/word-embeddings';
import { lesson as attentionMechanisms } from './lessons/attention-mechanisms';
import { lesson as transformerArchitecture } from './lessons/transformer-architecture';
import { lesson as textClassification } from './lessons/text-classification';
import { lesson as namedEntityRecognition } from './lessons/named-entity-recognition';
import { lesson as semanticSearch } from './lessons/semantic-search';
import { lesson as llmFundamentals } from './lessons/llm-fundamentals';
import { lesson as gptArchitecture } from './lessons/gpt-architecture';
import { lesson as openSourceLlms } from './lessons/open-source-llms';
import { lesson as promptEngineering } from './lessons/prompt-engineering';
import { lesson as contextWindows } from './lessons/context-windows';
import { lesson as llmTokenization } from './lessons/llm-tokenization';
import { lesson as fineTuning } from './lessons/fine-tuning';
import { lesson as alignment } from './lessons/alignment';
import { lesson as smallModels } from './lessons/small-models';
import { lesson as syntheticData } from './lessons/synthetic-data';
import { lesson as modelQuantization } from './lessons/model-quantization';
import { lesson as textGeneration } from './lessons/text-generation';
import { lesson as imageGeneration } from './lessons/image-generation';
import { lesson as audioGeneration } from './lessons/audio-generation';
import { lesson as videoGeneration } from './lessons/video-generation';
import { lesson as diffusionModels } from './lessons/diffusion-models';
import { lesson as multimodalAi } from './lessons/multimodal-ai';
import { lesson as visionLanguageModels } from './lessons/vision-language-models';
import { lesson as documentProcessing } from './lessons/document-processing';
import { lesson as embeddings } from './lessons/embeddings';
import { lesson as vectorDatabases } from './lessons/vector-databases';
import { lesson as chunkingStrategies } from './lessons/chunking-strategies';
import { lesson as retrievalStrategies } from './lessons/retrieval-strategies';
import { lesson as reranking } from './lessons/reranking';
import { lesson as hybridSearch } from './lessons/hybrid-search';
import { lesson as ragEvaluation } from './lessons/rag-evaluation';
import { lesson as agentArchitecture } from './lessons/agent-architecture';
import { lesson as toolCalling } from './lessons/tool-calling';
import { lesson as functionCalling } from './lessons/function-calling';
import { lesson as agentMemory } from './lessons/agent-memory';
import { lesson as planningReasoning } from './lessons/planning-reasoning';
import { lesson as multiAgentSystems } from './lessons/multi-agent-systems';
import { lesson as mcp } from './lessons/mcp';
import { lesson as agentOrchestration } from './lessons/agent-orchestration';
import { lesson as agentHarness } from './lessons/agent-harness';
import { lesson as agentSafetyEvals } from './lessons/agent-safety-evals';
import { lesson as langchain } from './lessons/langchain';
import { lesson as langgraph } from './lessons/langgraph';
import { lesson as llamaindex } from './lessons/llamaindex';
import { lesson as huggingFace } from './lessons/hugging-face';
import { lesson as transformersLibrary } from './lessons/transformers-library';
import { lesson as vllm } from './lessons/vllm';
import { lesson as ollama } from './lessons/ollama';
import { lesson as pinecone } from './lessons/pinecone';
import { lesson as weaviate } from './lessons/weaviate';
import { lesson as milvus } from './lessons/milvus';
import { lesson as chroma } from './lessons/chroma';
import { lesson as qdrant } from './lessons/qdrant';
import { lesson as pgvector } from './lessons/pgvector';
import { lesson as fastapi } from './lessons/fastapi';
import { lesson as flask } from './lessons/flask';
import { lesson as restApis } from './lessons/rest-apis';
import { lesson as webSockets } from './lessons/websockets';
import { lesson as authentication } from './lessons/authentication';
import { lesson as backgroundJobs } from './lessons/background-jobs';
import { lesson as streamingResponses } from './lessons/streaming-responses';
import { lesson as experimentTracking } from './lessons/experiment-tracking';
import { lesson as modelVersioning } from './lessons/model-versioning';
import { lesson as mlflowLesson } from './lessons/mlflow';
import { lesson as dvc } from './lessons/dvc';
import { lesson as modelMonitoring } from './lessons/model-monitoring';
import { lesson as ciCdPipelines } from './lessons/ci-cd-pipelines';
import { lesson as mlopsModelEvaluation } from './lessons/mlops-model-evaluation';
import { lesson as observability } from './lessons/observability';
import { lesson as docker } from './lessons/docker';
import { lesson as kubernetes } from './lessons/kubernetes';
import { lesson as cloudComputing } from './lessons/cloud-computing';
import { lesson as gpuInfrastructure } from './lessons/gpu-infrastructure';
import { lesson as modelServing } from './lessons/model-serving';
import { lesson as distributedTraining } from './lessons/distributed-training';
import { lesson as ray } from './lessons/ray';
import { lesson as awsAzureGcp } from './lessons/aws-azure-gcp';
import { lesson as promptInjectionDefense } from './lessons/prompt-injection-defense';
import { lesson as dataPrivacy } from './lessons/data-privacy';
import { lesson as modelSecurity } from './lessons/model-security';
import { lesson as aiRedTeaming } from './lessons/ai-red-teaming';
import { lesson as guardrails } from './lessons/guardrails';
import { lesson as responsibleAi } from './lessons/responsible-ai';
import { lesson as aiGovernance } from './lessons/ai-governance';
import { lesson as aiChatbot } from './lessons/ai-chatbot';
import { lesson as ragKnowledgeAssistant } from './lessons/rag-knowledge-assistant';
import { lesson as aiCodingAssistant } from './lessons/ai-coding-assistant';
import { lesson as recommendationEngine } from './lessons/recommendation-engine';
import { lesson as aiResearchAgent } from './lessons/ai-research-agent';
import { roadmap } from './roadmap';
import type { Lesson, LessonRef, Section } from './types';

export { roadmap };
export type { Fact, Lesson, LessonRef, Section, Step } from './types';

/** Lessons that have been written. Everything else shows a placeholder. */
const written: Lesson[] = [linearAlgebra, calculus, probabilityStatistics, optimization, discreteMathematics, python, sql, dataStructuresAlgorithms, objectOrientedProgramming, gitGithub, linuxCommandLine, numpy, pandas, matplotlib, scikitLearn, jupyterNotebook, pythonApis, dataCollection, dataCleaning, dataPreprocessing, etlEltPipelines, dataWarehousing, featureEngineering, supervisedLearning, unsupervisedLearning, reinforcementLearning, regressionClassification, clustering, modelEvaluation, hyperparameterTuning, neuralNetworks, cnns, rnnsLstms, transformers, pytorch, tensorflow, gpuComputing, tokenization, wordEmbeddings, attentionMechanisms, transformerArchitecture, textClassification, namedEntityRecognition, semanticSearch, llmFundamentals, gptArchitecture, openSourceLlms, promptEngineering, contextWindows, llmTokenization, fineTuning, alignment, syntheticData, modelQuantization, smallModels, textGeneration, imageGeneration, audioGeneration, videoGeneration, diffusionModels, multimodalAi, visionLanguageModels, documentProcessing, embeddings, vectorDatabases, chunkingStrategies, retrievalStrategies, reranking, hybridSearch, ragEvaluation, agentArchitecture, toolCalling, functionCalling, agentMemory, planningReasoning, multiAgentSystems, mcp, agentOrchestration, agentHarness, agentSafetyEvals, langchain, langgraph, llamaindex, huggingFace, transformersLibrary, vllm, ollama, pinecone, weaviate, milvus, chroma, qdrant, pgvector, fastapi, flask, restApis, webSockets, authentication, backgroundJobs, streamingResponses, experimentTracking, modelVersioning, mlflowLesson, dvc, modelMonitoring, ciCdPipelines, mlopsModelEvaluation, observability, docker, kubernetes, cloudComputing, gpuInfrastructure, modelServing, distributedTraining, ray, awsAzureGcp, promptInjectionDefense, dataPrivacy, modelSecurity, aiRedTeaming, guardrails, responsibleAi, aiGovernance, aiChatbot, ragKnowledgeAssistant, aiCodingAssistant, recommendationEngine, aiResearchAgent];
const byId = new Map(written.map((l) => [l.id, l]));

export interface Located {
  section: Section;
  ref: LessonRef;
  /** 0-based position inside the section. */
  index: number;
  /** 0-based position in the whole course. */
  order: number;
}

const flat: Located[] = [];
for (const section of roadmap) {
  section.lessons.forEach((ref, index) => flat.push({ section, ref, index, order: flat.length }));
}

export const allLessons = flat;
export const totalLessons = flat.length;

export function locate(id: string): Located | undefined {
  return flat.find((l) => l.ref.id === id);
}

export function isWritten(id: string): boolean {
  return byId.has(id);
}

export function getLesson(id: string): Lesson {
  const found = byId.get(id);
  if (found) return found;
  const at = locate(id);
  return placeholder(id, at?.ref.title ?? id, at?.section.title ?? '');
}

/** A one-step lesson for topics that are not written yet. */
function placeholder(id: string, title: string, section: string): Lesson {
  const actors: Record<string, ActorSpec> = {};
  [0, 1, 2].forEach((i) => {
    actors[`b${i}`] = { shape: 'block', x: i * 30, y: 0, w: 24, d: 24, h: 14 + i * 12, tone: 'ghost', delay: i * 120 };
  });
  actors.t = { shape: 'tag', x: 72, y: 12, z: 38, text: title, side: 'top', tone: 'ink', delay: 400 };
  return {
    id,
    steps: [{
      label: 'Coming soon',
      kind: 'Planned',
      title: `${title} is on the way`,
      body: [`This lesson is part of <strong>${section}</strong> and has not been written yet.`, 'Pick a lesson marked with a dot in the sidebar to see a finished one.'],
      facts: [],
      scene: () => ({ actors }),
    }],
  };
}
