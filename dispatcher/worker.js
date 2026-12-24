// Optional timer for Cloudflare's free plan. It starts the forecast workflow on time, because GitHub
// delivers only part of its own scheduled runs. A run that finds nothing new spends nothing.
// GITHUB_TOKEN: a fine-grained token for this one repository with "Actions: read and write" only.

export default {
  async scheduled(event, env) {
    const url = `https://api.github.com/repos/${env.GITHUB_REPO}/actions/workflows/forecast.yml/dispatches`;
    const response = await fetch(url, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_TOKEN}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "forecast-bot-timer",
        "X-GitHub-Api-Version": "2022-11-28",
      },
      body: JSON.stringify({ ref: "main" }),
    });
    if (!response.ok) throw new Error(`GitHub answered ${response.status}`);
  },
};
