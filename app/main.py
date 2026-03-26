import argparse
import json
import os
import sys
import subprocess

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "description": "Read and return the contents of a file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path to the file to read",
                                }
                            },
                            "required": ["file_path"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Write",
                        "description": "Write content to a file",
                        "parameters": {
                            "type": "object",
                            "required": ["file_path", "content"],
                            "properties": {
                                "file_path": {
                                    "type": "string",
                                    "description": "The path of the file to write to",
                                },
                                "content": {
                                    "type": "string",
                                    "description": "The content to write to the file",
                                },
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "Bash",
                        "description": "Execute a shell command",
                        "parameters": {
                            "type": "object",
                            "required": ["command"],
                            "properties": {
                                "command": {
                                    "type": "string",
                                    "description": "The command to execute",
                                }
                            },
                        },
                    },
                },
            ],
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message
        messages.append(message)

        if message.tool_calls and len(message.tool_calls) > 0:
            for tool_call in message.tool_calls:
                function_name = tool_call.function.name

                # OpenAI-compatible APIs return function arguments as a JSON string.
                function_args = json.loads(tool_call.function.arguments)

                if function_name == "Read":
                    file_path = function_args["file_path"]
                    try:
                        with open(file_path, "r") as f:
                            file_contents = f.read()
                    except Exception as e:
                        file_contents = f"Error reading file: {str(e)}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": file_contents,
                        }
                    )
                elif function_name == "Write":
                    file_path = function_args["file_path"]
                    content = function_args["content"]
                    try:
                        with open(file_path, "w") as f:
                            f.write(content)
                        result = "File written successfully"
                    except Exception as e:
                        result = f"Error writing file: {str(e)}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
                elif function_name == "Bash":
                    command = function_args["command"]
                    try:
                        proc = subprocess.run(
                            command, shell=True, check=True, capture_output=True, text=True
                        )
                        output = proc.stdout + proc.stderr

                    except Exception as e:
                        output = f"Error executing command: {str(e)}"
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": output,
                        }
                    )
        else:
            print(message.content if message.content is not None else "")
            break


if __name__ == "__main__":
    main()
