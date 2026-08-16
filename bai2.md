# Bài 2: Tính toán — Cơ chế Tokenization & Context Window

## Bối cảnh

- Tài liệu Tiếng Việt: ~8,000 từ thô ≈ **12,000 tokens** (đặc thù tokenizer Tiếng Việt)
- Model local: Qwen2.5-Coder 7B chạy qua Ollama, **Context Window = 8,192 tokens**
- Gửi **toàn bộ tài liệu + prompt tóm tắt** trong một request duy nhất

---

## 1. Tokenization là gì? Vì sao Tiếng Việt tốn nhiều token hơn Tiếng Anh?

### Khái niệm Tokenization

**Tokenization** là bước đầu tiên trong pipeline xử lý văn bản của LLM: chia chuỗi văn bản thô thành các đơn vị nhỏ gọi là **token** (có thể là từ, một phần của từ, hoặc thậm chí vài ký tự/byte). Mỗi token được ánh xạ sang một ID số nguyên trong vocabulary (bảng từ vựng) trước khi đưa vào model.

Các tokenizer phổ biến của LLM hiện nay:
- **BPE (Byte-Pair Encoding)** — dùng bởi GPT, Llama, DeepSeek: bắt đầu từ từng ký tự/byte, lặp đi lặp lại ghép cặp ký tự xuất hiện nhiều nhất thành một token mới theo danh sách "merge rules" học được từ **corpus huấn luyện**.
- **SentencePiece (Unigram)** — dùng bởi Qwen: tương tự nhưng huấn luyện trực tiếp trên dữ liệu thô và dùng thuật toán xác suất.

Điểm mấu chốt: vocabulary và merge rules được tối ưu cho **ngôn ngữ chiếm đa số trong dữ liệu huấn luyện tokenizer — hầu hết là Tiếng Anh**.

### Vì sao Tiếng Việt tốn nhiều token hơn?

1. **Hệ thống dấu thanh (diacritics)**: Tiếng Việt dùng bảng chữ cái Latin kèm dấu và ký tự đặc biệt (ă, â, ê, ô, ơ, ư, đ + 6 thanh dấu). Các ký tự có dấu (à, ả, ã, á, ạ...) không có sẵn trong bảng merge rules tối ưu cho tiếng Anh → một từ tiếng Việt bị tách thành **nhiều sub-token nhỏ (thậm chí ở mức ký tự/byte)**. Ví dụ từ "được" có thể bị tách thành 2–3 token, trong khi "the" chỉ là 1 token.

2. **Corpus huấn luyện chủ yếu là tiếng Anh**: các token phổ biến tiếng Anh ("the", "and", "ing", "tion"...) chiếm chỗ trong vocabulary; từ vựng tiếng Việt ít được "ưu tiên" ghép thành token dài → rơi xuống mức token ngắn, token/không gian thông tin cao hơn.

3. **Từ ghép và cấu trúc âm tiết**: Tiếng Việt là ngôn ngữ đơn âm tiết, từ được tạo bằng ghép các âm tiết (ví dụ "học sinh", "nhà trường"); mỗi âm tiết riêng lẻ thường trở thành 1–2 token, trong khi từ tiếng Anh tương đương thường chỉ 1 token hoặc 1 gốc từ + hậu tố.

Kết quả thực nghiệm: **cùng một ý nghĩa, văn bản tiếng Việt thường tốn nhiều token hơn tiếng Anh từ 1.3x đến 2x**, đúng như dữ kiện đề bài (8,000 từ → 12,000 tokens, tỉ lệ trung bình ~1.5 token/từ).

Ví dụ minh họa (gần đúng trên tokenizer Qwen/Llama):

```
Tiếng Anh: "hello"                          → 1 token
Tiếng Việt: "xin chào"                      → 2–3 tokens
Tiếng Anh: "development"                    → 1–2 tokens
Tiếng Việt: "phát triển" (có dấu)           → 3–4 tokens
```

---

## 2. Hiện tượng xảy ra khi gửi request tóm tắt

**Request thất bại do tràn Context Window (Context Overflow / Truncation).**

### Nguyên nhân — Khái niệm Context Window

**Context Window** là số token tối đa mà model có thể "nhìn thấy" trong một lần suy luận, bao gồm **prompt (input) + phần sinh ra (output)**. Với Qwen2.5-Coder 7B qua Ollama, mặc định `num_ctx = 8192`.

Khi gửi request:
- Tổng input = **12,000 tokens (tài liệu) + ~100–200 tokens (prompt tóm tắt) ≈ 12,200 tokens**
- 12,200 > 8,192 → vượt giới hạn.

Với backend llama.cpp của Ollama, hành vi mặc định là **truncate**: phần vượt quá sẽ bị cắt bỏ khỏi context (thường cắt **phần đầu bị kéo ra ngoài** hoặc báo lỗi `prompt is too long` / `context overflow` tùy cấu hình).

### Hậu quả đối với chất lượng tóm tắt

1. **Thông tin bị cắt**: model chỉ nhìn thấy ~8,000 token đầu tiên của tài liệu; **phần giữa và cuối tài liệu hoàn toàn biến mất** khỏi context. Bản tóm tắt không thể phản ánh nội dung toàn văn bản.
2. **Chất lượng sai lệch nghiêm trọng**: tóm tắt chỉ mang tính "đầu văn bản", bỏ sót kết luận, yêu cầu kỹ thuật quan trọng thường nằm ở cuối tài liệu → gây hiểu lầm cho học viên.
3. **Có thể lỗi hoàn toàn**: một số cấu hình trả về lỗi thay vì output; ngay cả khi trả output, model cũng đã dùng hết cửa sổ để đọc prompt hầu như không còn "không gian suy nghĩ" cho phần sinh.
4. **Lãng phí tài nguyên**: 8K token context luôn bị lấp đầy → thời gian prefill dài, tốn VRAM/CPU mà kết quả không hoàn chỉnh.

---

## 3. Hai giải pháp kỹ thuật khắc phục

### Giải pháp 1: Chunking + MapReduce (chia nhỏ và rút gọn dần)

Không bao giờ đưa toàn bộ tài liệu vào một request:

```
BƯỚC 1 (MAP): Chia tài liệu thành N chunk, mỗi chunk ≤ 1,500 tokens (~1,000 từ)
              → gửi N request, mỗi request: "Hãy tóm tắt đoạn sau" + chunk_i
              → thu được N bản tóm tắt ngắn (mỗi bản ~150–300 tokens)

BƯỚC 2 (REDUCE): Ghép N bản tóm tắt thành prompt tổng (≤ ~2,000 tokens)
                 → gửi 1 request cuối: "Tổng hợp các tóm tắt thành một bản hoàn chỉnh"
```

- Mỗi bước đều nằm gọn trong 8,192 tokens → **không bao giờ tràn context**.
- **Toàn bộ nội dung tài liệu được xử lý** (không-trong-đầu-cắt-đuôi như truncate).
- Có thể chạy song song các request MAP (thư viện Spring AI hỗ trợ qua `DocumentReader` + `TokenTextSplitter` + MapReduce logic tùy chỉnh).

### Giải pháp 2: Tăng Context Window trong Modelfile của Ollama

Tạo file `Modelfile` kế thừa model gốc và tăng `num_ctx`:

```
# Modelfile
FROM qwen2.5-coder:7b
PARAMETER num_ctx 32768
```

```bash
ollama create qwen2.5-coder-16k -f Modelfile
```

- Qwen2.5-Coder 7B hỗ trợ tới 32K tokens, nên `num_ctx 32768` đủ chứa 12,000 tokens tài liệu + output.
- Gọi model mới: `localhost:11434` với model `qwen2.5-coder-16k`.
- **Nhược điểm**: tăng VRAM đáng kể (context càng dài, `KV-cache` càng tốn memory — trên 7B, 32K context thường cần tối thiểu ~16–20GB VRAM nếu dùng đủ KV cache); thời gian xử lý dài; chất lượng vẫn giảm dần khi prompt quá dài ("Lost in the Middle").

### Giải pháp bổ sung (thứ 3) — RAG / Tóm tắt có chọn lọc

Nếu nhu cầu thực tế là "trả lời câu hỏi về tài liệu" thay vì tóm tắt toàn bộ: nhúng (embed) tài liệu thành vector, khi có câu hỏi chỉ truy vấn **các đoạn liên quan nhất** (top-k chunks) rồi đưa vào prompt → context luôn nhỏ, chính xác hơn tóm tắt toàn văn và tiết kiệm chi phí token.

---

## 4. Kết luận

- Tokenization là bước chia văn bản thành token; tokenizer được tối ưu cho tiếng Anh nên Tiếng Việt (dấu thanh, từ đơn âm tiết, corpus ít) tốn nhiều token hơn.
- Gửi 12,000 tokens vào context 8,192 tokens → **context overflow**: input bị truncate, model chỉ "đọc" được phần đầu tài liệu → bản tóm tắt thiếu/sai, thậm chí lỗi request.
- Khắc phục hiệu quả nhất là kết hợp: **Chunking + MapReduce** (đảm bảo độ chính xác, không đổi hạ tầng) và/hoặc **tăng `num_ctx` trong Modelfile** (đơn giản nhưng tốn VRAM); RAG là lựa chọn tốt khi mục tiêu chuyển sang hỏi-đáp có chọn lọc.