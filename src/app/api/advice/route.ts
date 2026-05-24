export async function POST(request: Request) {
  const { postureData } = await request.json();

  if (!postureData || !postureData.issues || postureData.issues.length === 0) {
    return Response.json({ advice: "" });
  }

  const apiKey = process.env.DEEPSEEK_API_KEY;
  if (!apiKey) {
    return Response.json({
      advice: "请设置 DEEPSEEK_API_KEY 环境变量以获取 AI 建议。",
    });
  }

  const issueDescriptions = postureData.issues
    .map(
      (issue: { type: string; severity: number; detail: string }) =>
        `- ${issue.type}(严重程度: ${(issue.severity * 100).toFixed(0)}%): ${issue.detail}`
    )
    .join("\n");

  const prompt = `你是一位专业的姿势矫正专家。用户当前的坐姿存在以下问题：
${issueDescriptions}

请给出1-2句简洁的个性化纠正建议（中文，不超过50字）。直接给出建议，不要问候语。`;

  try {
    const response = await fetch("https://api.deepseek.com/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model: "deepseek-chat",
        messages: [
          { role: "system", content: "你是一位专业的姿势矫正专家。回复要简洁专业。" },
          { role: "user", content: prompt },
        ],
        max_tokens: 150,
        stream: false,
      }),
    });

    if (!response.ok) {
      console.error("DeepSeek API error:", response.status, await response.text());
      return Response.json({
        advice: "你的坐姿需要调整，请注意挺直背部，放松肩膀。",
      });
    }

    const data = await response.json();
    const advice = data.choices?.[0]?.message?.content || "";

    return Response.json({ advice: advice.trim() });
  } catch (error) {
    console.error("DeepSeek API error:", error);
    return Response.json({
      advice: "你的坐姿需要调整，请注意挺直背部，放松肩膀。",
    });
  }
}