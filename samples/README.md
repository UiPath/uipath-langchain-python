# Project Samples

## [AML alert triage agent](aml-alert-triage-agent)
This sample demonstrates a coded LangGraph agent that triages anti-money-laundering alerts by splitting the work: the UiPath LLM Gateway extracts facts and writes the rationale, while an external decision model (TypeSafe Jev) makes every typed, calibrated decision. It includes a 12-alert eval set and a switchable decider for a head-to-head comparison.

## [Calculator agent](calculator-agent)
This sample demonstrates a simple LangGraph agent that performs basic arithmetic operations and showcases nested traced invocations.

## [Chat agent](chat-agent)
This sample shows how to build an AI assistant using LangGraph and Tavily search for movie research and recommendations.

## [Company research agent](company-research-agent)
This sample demonstrates how to create an agent that researches companies and develops outreach strategies using web search capabilities.

## [Data Fabric coded agent](datafabric-coded-agent)
This sample demonstrates a coded LangGraph agent using the same Data Fabric query-tool core as low-code entity-set contexts, including runtime entity and folder overrides.

## [Ontology coded agent](ontology-coded-agent)
This sample demonstrates a coded LangGraph agent that queries a deployed ontology with the same ontology tool as low-code ontology contexts.

## [Email organizer agent](email-organizer-agent)
This sample shows how to automate Outlook inbox organization with AI-powered rule suggestions and human-in-the-loop approval.

## [HITL inbox server](hitl-inbox-server)
This sample demonstrates a FastAPI server for managing human-in-the-loop workflows with job submissions and inbox message approvals.

## [Joke agent](joke-agent)
This sample demonstrates a LangGraph agent that generates family-friendly jokes on a given topic, showcasing a middleware-based guardrails stack for PII detection, prompt injection prevention, and content validation, with human-in-the-loop escalation when PII is detected in the input.

## [Joke agent (decorator-based guardrails)](joke-agent-decorator)
This sample shows how to use the unified `@guardrail` decorator to apply guardrails to LLM factories, tools, agent factories, graph nodes, and plain Python functions — without a middleware stack.

## [Joke agent (Bring Your Own Guardrail)](joke-agent-bring-your-own-guardrail)
This sample guards a joke agent with a customer-managed validator (BYOG): your own guardrail vendor connected through Integration Service and referenced by validator name + connection id. It shows both flavors in one agent — `UiPathByoGuardrailMiddleware` logging on the agent scope, `ByoValidator` with the `@guardrail` decorator blocking on the LLM scope.

## [CV screener agent](cv-screener-agent)
This sample screens a job application with guardrails that read the attached and produced files. It ports a low-code agent from the Agents e2e suite and mixes both guardrail flavors in one agent: `@guardrail` on the LLM factory and the Analyze Files tool and middleware on the agent, with a `PARITY_CHECK` switch that adds the other flavor of each guardrail.

## [Multi agent supervisor, researcher, coder](multi-agent-supervisor-researcher-coder)
This sample showcases a multi-agent system, involving a supervisor, a researcher, and a coder working in coordination to tackle complex tasks.

## [Multi agent planner, researcher, coder distributed](multi-agent-planner-researcher-coder-distributed)
Here, a multi-agent system breaks down complex tasks into discreet steps, routing them to specialized agents. Each agent operates **independently** and can be deployed as a separate process. The system includes a planner, researcher, and coder agent.

## [RAG-quiz-generator](RAG-quiz-generator)
The RAG Sample project demonstrates the implementation of a Retrieval-Augmented Generation (RAG) system using [UiPath Context Grounding](https://docs.uipath.com/automation-cloud/automation-cloud/latest/admin-guide/about-context-grounding).

## [Retrieval chain](retrieval-chain)
This example shows how to retrieve relevant documents for a query, using the UiPath Context Grounding vectorstore. It also integrates this into a Langchain retrieval chain for response formulation.

## [Simple local MCP](simple-local-mcp)
This sample shows how to create an agent using LangGraph with multiple tool servers via the MCP (Model Context Protocol) standard.

## [Simple remote MCP](simple-remote-mcp)
This sample demonstrates the creation of an agent using LangGraph, which connects to a remote MCP (Model Context Protocol) Server.

## [DeepAgent workspace files](deepagent-workspace-files)
This sample shows a DeepAgents agent whose files are real files on disk and survive a suspend and resume in an Orchestrator job, using `UiPathWorkspaceBackend`.

## [Simple DeepAgent](simple-deepagent)
This sample demonstrates using the DeepAgents library to create an agent with advanced planning, sub-agent delegation, and web search capabilities.

## [OAuth external apps agent](oauth-external-apps-agent)
This sample shows how to build a LangGraph agent that connects to a remote UiPath MCP server using OAuth authentication through an external UiPath application for dynamic access token management.

## [Skills agent](skills-agent)
This sample demonstrates a coded LangGraph agent bound to two skill bundles: it lists their skills in the system prompt, loads a skill's instructions on demand with the `load_skill` tool, and reports which skills it used. It runs against the sample's own `skills/` folder while the Orchestrator Skills API is in preview.

## [Ticket classification](ticket-classification)
This sample demonstrates automatic classification of support tickets into categories. It includes a human approval step via UiPath Action Center.

## [Wait until timeout agent](wait-until-timeout-agent)
This sample demonstrates waiting for whichever happens first: a child UiPath process completes, or a timer expires.
