
/* =================================
   EDUMIND AI — FRONTEND LOGIC
================================= */

// STATUS HANDLER
function setStatus(id, msg, type = "") {
    const el = document.getElementById(id);
    if (!el) return;

    el.textContent = msg;
    el.className = "status " + type;
}


// BUTTON LOADING HANDLER
function setLoading(button, loading, originalText) {
    button.disabled = loading;

    if (loading) {
        button.dataset.originalText = button.innerHTML;
        button.innerHTML = "⏳ Please wait...";
    } else {
        button.innerHTML = button.dataset.originalText || originalText;
    }
}


// SAFE API RESPONSE HANDLER
async function getResponseData(res, fallbackMessage) {
    let data;

    try {
        data = await res.json();
    } catch {
        throw new Error("Server returned an invalid response.");
    }

    if (!res.ok) {
        throw new Error(data.error || fallbackMessage);
    }

    return data;
}


// =================================
// FILE SELECTION
// =================================

document.addEventListener("DOMContentLoaded", () => {

    const fileInput = document.getElementById("fileInput");

    if (fileInput) {
        fileInput.addEventListener("change", () => {

            const uploadArea = document.querySelector(".upload-area");

            if (!fileInput.files.length) return;

            const file = fileInput.files[0];

            const strong = uploadArea.querySelector("strong");
            const small = uploadArea.querySelector("small");

            strong.textContent = file.name;
            small.textContent =
                `${(file.size / (1024 * 1024)).toFixed(2)} MB · Ready to upload`;
        });
    }

    // ENTER TO ASK, SHIFT + ENTER FOR NEW LINE
    const queryInput = document.getElementById("queryInput");

    if (queryInput) {
        queryInput.addEventListener("keydown", (event) => {

            if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                askQuestion();
            }

        });
    }

});


// =================================
// FILE UPLOAD
// =================================

async function uploadFile() {

    const input = document.getElementById("fileInput");

    if (!input.files.length) {
        return setStatus(
            "uploadStatus",
            "Please select a file first.",
            "err"
        );
    }

    const formData = new FormData();
    formData.append("file", input.files[0]);

    const btn = document.getElementById("uploadBtn");

    setLoading(btn, true);
    setStatus(
        "uploadStatus",
        "Uploading and indexing your study material...",
        "loading"
    );

    try {

        const res = await fetch("/upload", {
            method: "POST",
            body: formData
        });

        const data = await getResponseData(
            res,
            "Upload failed."
        );

        setStatus(
            "uploadStatus",
            `Successfully indexed ${data.total_chunks} chunks from ${data.source || input.files[0].name}.`,
            "ok"
        );

        input.value = "";

        const strong = document.querySelector(".upload-area strong");
        const small = document.querySelector(".upload-area small");

        strong.textContent = "Choose a file";
        small.textContent = "PDF, PPT, PPTX, TXT, MP3, WAV, MP4";

    } catch (err) {

        setStatus("uploadStatus", err.message, "err");

    } finally {

        setLoading(btn, false, "Upload &amp; Index");

    }
}


// =================================
// YOUTUBE VIDEO INDEXING
// =================================

async function indexYouTube() {

    const url = document.getElementById("ytUrl").value.trim();

    if (!url) {
        return setStatus(
            "ytStatus",
            "Please enter a YouTube video URL.",
            "err"
        );
    }

    const btn = document.getElementById("ytBtn");
    const playlistBtn = document.getElementById("playlistBtn");

    btn.disabled = true;
    playlistBtn.disabled = true;

    setLoading(btn, true);

    setStatus(
        "ytStatus",
        "Extracting transcript and indexing YouTube video...",
        "loading"
    );

    try {

        const res = await fetch("/youtube", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ url })
        });

        const data = await getResponseData(
            res,
            "Failed to index YouTube video."
        );

        setStatus(
            "ytStatus",
            `Video indexed successfully. ${data.total_chunks} chunks added.`,
            "ok"
        );

    } catch (err) {

        setStatus("ytStatus", err.message, "err");

    } finally {

        setLoading(btn, false, "Index Video");
        playlistBtn.disabled = false;

    }
}


// =================================
// YOUTUBE PLAYLIST INDEXING
// =================================

async function indexPlaylist() {

    const url = document.getElementById("ytUrl").value.trim();
    const maxVal = document.getElementById("maxVideos").value;

    if (!url) {
        return setStatus(
            "ytStatus",
            "Please enter a YouTube playlist URL.",
            "err"
        );
    }

    if (maxVal && (!Number.isInteger(Number(maxVal)) || Number(maxVal) < 1)) {
        return setStatus(
            "ytStatus",
            "Maximum videos must be a positive integer.",
            "err"
        );
    }

    const btn = document.getElementById("playlistBtn");
    const ytBtn = document.getElementById("ytBtn");

    btn.disabled = true;
    ytBtn.disabled = true;

    setLoading(btn, true);

    setStatus(
        "ytStatus",
        "Extracting playlist videos and indexing transcripts. This may take some time...",
        "loading"
    );

    try {

        const payload = { url };

        if (maxVal) {
            payload.max_videos = parseInt(maxVal, 10);
        }

        const res = await fetch("/playlist", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(payload)
        });

        const data = await getResponseData(
            res,
            "Failed to index playlist."
        );

        const failed = data.failed_videos || [];

        let message =
            `Playlist: ${data.playlist_title || "YouTube Playlist"}\n` +
            `Successfully indexed: ${data.processed_videos} videos\n` +
            `Total chunks: ${data.total_chunks}`;

        if (failed.length) {

            message += `\n\nFailed videos (${failed.length}):`;

            failed.forEach((video) => {

                message +=
                    `\n• ${video.title || video.url || "Unknown video"}` +
                    `: ${video.error || "Unknown error"}`;

            });

        }

        setStatus(
            "ytStatus",
            message,
            data.processed_videos > 0 ? "ok" : "err"
        );

    } catch (err) {

        setStatus("ytStatus", err.message, "err");

    } finally {

        setLoading(btn, false, "Index Playlist");
        ytBtn.disabled = false;

    }
}


// =================================
// RENDER AI ANSWER
// =================================

function renderAnswer(answer) {

    const answerBox = document.getElementById("answerBox");

    if (!answer) {
        answerBox.textContent = "No answer was returned.";
        return;
    }

    // Remove escaped Markdown asterisks
    let safeText = answer.replace(/\\\*/g, "*");

    // Escape HTML to prevent XSS
    safeText = safeText
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#039;");

    // Render bold Markdown
    safeText = safeText.replace(
        /\*\*(.*?)\*\*/g,
        "<strong>$1</strong>"
    );

    // Preserve line breaks
    answerBox.innerHTML = safeText.replace(/\n/g, "<br>");
}


// =================================
// ASK AI ASSISTANT
// =================================

async function askQuestion() {

    const queryInput = document.getElementById("queryInput");
    const query = queryInput.value.trim();

    if (!query) {
        return setStatus(
            "askStatus",
            "Please enter a question.",
            "err"
        );
    }

    const btn = document.getElementById("askBtn");

    setLoading(btn, true);

    setStatus(
        "askStatus",
        "Searching your study materials and generating an answer...",
        "loading"
    );

    document.getElementById("resultContainer").style.display = "none";

    try {

        const res = await fetch("/ask", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ query })
        });

        const data = await getResponseData(
            res,
            "Failed to generate answer."
        );

        // ANSWER
        renderAnswer(data.answer);

        document.getElementById("resultContainer").style.display = "block";

        // SOURCES
        renderSources(data.sources || []);

        // RECOMMENDED VIDEOS
        renderVideos(
            data.recommended_videos || data.videos || []
        );

        setStatus("askStatus", "", "");

    } catch (err) {

        setStatus("askStatus", err.message, "err");

    } finally {

        setLoading(btn, false, "Ask Assistant");

    }
}


// =================================
// RENDER SOURCES
// =================================

function renderSources(sources) {

    const section = document.getElementById("sourcesSection");
    const list = document.getElementById("sourcesList");

    list.innerHTML = "";

    if (!sources || !sources.length) {
        section.style.display = "none";
        return;
    }

    const groups = new Map();

    sources.forEach((source) => {

        if (typeof source === "string") {

            const key = source;

            if (!groups.has(key)) {
                groups.set(key, { title: source, items: [] });
            }

            groups.get(key).items.push(source);
            return;
        }

        const key = source.video_id
            ? `video:${source.video_id}`
            : `source:${source.source || source.title || "Study Material"}`;

        if (!groups.has(key)) {

            groups.set(key, {
                title: source.video_title || source.source || source.title || "Study Material",
                video_id: source.video_id,
                items: []
            });

        }

        groups.get(key).items.push(source);

    });

    groups.forEach((group) => {

        const card = document.createElement("div");
        card.className = "source-item";

        const title = document.createElement("strong");
        title.textContent = group.title;
        card.appendChild(title);

        if (group.video_id) {

            const id = document.createElement("p");
            id.textContent = `Video ID: ${group.video_id}`;
            card.appendChild(id);

        }

        group.items.forEach((source) => {

            const chunk = document.createElement("div");
            chunk.className = "source-chunk";

            if (typeof source === "object") {

                if (source.start_timestamp && source.video_id) {

                    const link = document.createElement("a");
                    const seconds = Math.floor(Number(source.start_time));

                    link.href = `https://www.youtube.com/watch?v=${encodeURIComponent(source.video_id)}&t=${seconds}s`;
                    link.target = "_blank";
                    link.rel = "noopener noreferrer";

                    link.textContent =
                        `Watch: ${source.start_timestamp}` +
                        (source.end_timestamp ? ` – ${source.end_timestamp}` : "");

                    chunk.appendChild(link);

                }

                if (source.page_numbers?.length) {

                    const page = document.createElement("p");
                    page.textContent = `Pages: ${source.page_numbers.join(", ")}`;
                    chunk.appendChild(page);

                }

                if (source.text) {

                    const snippet = document.createElement("p");
                    snippet.className = "source-snippet";

                    snippet.textContent = source.text.length > 250
                        ? source.text.substring(0, 250) + "..."
                        : source.text;

                    chunk.appendChild(snippet);

                }

            }

            card.appendChild(chunk);

        });

        list.appendChild(card);

    });

    section.style.display = "block";
}


// =================================
// RENDER RECOMMENDED VIDEOS
// =================================

function renderVideos(videos) {

    const section = document.getElementById("videosSection");
    const list = document.getElementById("videosList");

    list.innerHTML = "";

    if (!videos.length) {
        section.style.display = "none";
        return;
    }

    videos.forEach((video) => {

        const item = document.createElement("div");
        item.className = "video-item";

        const title = document.createElement("strong");

        title.textContent =
            video.title || "Recommended Lecture";

        item.appendChild(title);

        if (video.url) {

            const link = document.createElement("a");

            link.href = video.url;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            link.textContent = "Watch Lecture →";

            item.appendChild(link);

        }

        if (video.relevance || video.verdict) {

            const badge = document.createElement("span");

            badge.className = "badge";
            badge.textContent =
                video.relevance || video.verdict;

            item.appendChild(badge);

        }

        if (video.timestamp) {

            const timestamp = document.createElement("span");

            timestamp.className = "video-ts";
            timestamp.textContent = `Timestamp: ${video.timestamp}`;

            item.appendChild(timestamp);

        }

        list.appendChild(item);

    });

    section.style.display = "block";
}
