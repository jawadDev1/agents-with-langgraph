import { createAgent, tool } from "langchain";
import * as z from "zod";
// import 'dotenv/config';

const handleWeatherCall = async (input) => {
  console.log("INPUT :: ==> ", input);

  return `It's always sunny in ${input.city}`;
};

const getWeather = tool(handleWeatherCall, {
  name: "get_weather",
  description: "Get the weather for a given city",
  schema: z.object({
    city: z.string().describe("The city to get weather for"),
  }),
});

const agent = createAgent({
  model: "google-genai:gemini-2.5-flash-lite",
  tools: [getWeather],
});

const result = await agent.invoke({
  messages: [{ role: "human", content: "What's the weather in Lahore" }],
});

console.log("Result :: ", result.messages);
