import { tool } from "@langchain/core/tools";
import {
  ConditionalEdgeRouter,
  END,
  GraphNode,
  MessagesValue,
  ReducedValue,
  START,
  StateGraph,
  StateSchema,
} from "@langchain/langgraph";
import {
  AIMessage,
  HumanMessage,
  initChatModel,
  SystemMessage,
  ToolMessage,
} from "langchain";
import { z } from "zod";

// Message && LLM Calls State
const MessageState = new StateSchema({
  messages: MessagesValue,
  llmCalls: new ReducedValue(z.number().default(0), {
    reducer: (x, y) => x + y,
  }),
});

const model = await initChatModel("gemini-2.5-flash-lite", {
  modelProvider: "google-genai",
  temperature: 0.5,
  timeout: 600_000,
  maxTokens: 25000,
});

// Tools
const add = tool(({ a, b }: { a: number; b: number }) => a + b, {
  name: "add",
  description: "Add two numbers a and b",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("second number"),
  }),
});

const multiply = tool(({ a, b }: { a: number; b: number }) => a * b, {
  name: "multiply",
  description: "Multiply two numbers a and b",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("second number"),
  }),
});

const divide = tool(({ a, b }: { a: number; b: number }) => a / b, {
  name: "divide",
  description: "Divide two numbers a and b",
  schema: z.object({
    a: z.number().describe("First number"),
    b: z.number().describe("second number"),
  }),
});

const toolsByName = {
  [add.name]: add,
  [multiply.name]: multiply,
  [divide.name]: divide,
};

const tools = Object.values(toolsByName);
const modelWithTools = model.bindTools(tools);

// Model Node
// model node calls an LLM and decides weather to call a tool or not
const llmCall: GraphNode<typeof MessageState> = async (state) => {
  const response = await modelWithTools.invoke([
    new SystemMessage(
      "You are a helpful assistant tasked with performing arithmetic on a set of inputs.",
    ),
    ...state.messages,
  ]);

  return {
    messages: [response],
    llmCalls: 1,
  };
};

// Tool Node
// tool node is used to call a tool and return the result
const toolNode: GraphNode<typeof MessageState> = async (state) => {
  const lastMessage = state.messages.at(-1);

  if (lastMessage === null || !AIMessage.isInstance(lastMessage)) {
    return { messages: [] };
  }

  const result: ToolMessage[] = [];

  for (const toolCall of lastMessage.tool_calls ?? []) {
    const tool = toolsByName[toolCall.name];
    const observation = await tool.invoke(toolCall);
    result.push(observation);
  }

  return { messages: result };
};

const shouldContinue: ConditionalEdgeRouter<typeof MessageState> = (state) => {
  const lastMessage = state.messages.at(-1);

  // Check if it's an AIMessage before accessing tool_calls
  if (!lastMessage || !AIMessage.isInstance(lastMessage)) {
    return END;
  }

  // If the LLM makes a tool call, then perform an action
  if (lastMessage.tool_calls?.length) {
    return "toolNode";
  }

  // Otherwise, we stop (reply to the user)
  return END;
};

const agent = new StateGraph(MessageState)
  .addNode("llmCall", llmCall)
  .addNode("toolNode", toolNode)
  .addEdge(START, "llmCall")
  .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
  .addEdge("toolNode", "llmCall")
  .compile();

const result = await agent.invoke({
  messages: [new HumanMessage("Add 3 and 4.")],
});

for (const message of result.messages) {
  console.log(`[${message.type}]: ${message.text}`);
}
