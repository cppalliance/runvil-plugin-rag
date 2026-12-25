-- Installation is pure. The Engine seals the exported table before any block runs.
local function arguments(name, options, allowed)
    local args = { index = name }
    if options ~= nil then
        assert(type(options) == "table", "rag options must be a table")
        for key, value in pairs(options) do
            assert(allowed[key], "unknown rag option " .. tostring(key))
            args[key] = value
        end
    end
    return args
end

local function create(name, options)
    local args = arguments(name, options, {method=true, chunk_chars=true, overlap=true})
    return tools.call("rag/create", args)
end

local function add(name, text, meta)
    local args = arguments(name, meta, {id=true, url=true, title=true})
    args.text = text
    return tools.call("rag/add", args)
end

local function remove(name, id)
    return tools.call("rag/remove", {index=name, id=id})
end

local function clear(name)
    return tools.call("rag/clear", {index=name})
end

local function query(name, question, options)
    local args = arguments(name, options, {top_k=true, id=true, url=true})
    args.query = question
    return tools.call("rag/query", args)
end

local separator = "\n...\n"

-- Keep documents in first-hit order. Within a document only source order
-- determines whether a newly selected chunk bridges two earlier passages.
local function combine(selected)
    local docs, order = {}, {}
    for _, hit in ipairs(selected) do
        if docs[hit.id] == nil then
            docs[hit.id] = {}
            order[#order + 1] = docs[hit.id]
        end
        local chunks = docs[hit.id]
        chunks[#chunks + 1] = hit
    end
    local output = {}
    for _, chunks in ipairs(order) do
        table.sort(chunks, function(a,b) return a.start_char < b.start_char end)
        local last = 0
        for _, hit in ipairs(chunks) do
            if hit.start_char > last + 1 or last == 0 then
                output[#output + 1] = hit.text
            elseif hit.end_char > last then
                local next_char = last - hit.start_char + 2
                -- Lua 5.5 also returns the final byte of that character.
                local first = utf8.offset(hit.text, next_char)
                output[#output] = output[#output] .. hit.text:sub(first)
            end
            last = math.max(last, hit.end_char)
        end
    end
    return table.concat(output, separator)
end

local function context(name, question, options)
    local args = arguments(name, options, {top_k=true, id=true, url=true, max_chars=true})
    local limit = args.max_chars
    if limit == nil then limit = 4000 end
    assert(type(limit) == "number" and limit >= 1 and limit <= 131072 and limit % 1 == 0,
           "max_chars must be an integer from 1 through 131072")
    args.max_chars = nil
    args.query = question
    local hits = tools.call("rag/query", args)
    local selected, result = {}, ""
    for _, hit in ipairs(hits) do
        selected[#selected+1] = hit
        local candidate = combine(selected)
        if utf8.len(candidate) <= limit then
            result = candidate
        elseif #selected == 1 then
            return candidate:sub(1, utf8.offset(candidate, limit+1)-1)
        else
            selected[#selected] = nil
        end
    end
    return result
end

rag = {create=create, add=add, remove=remove, clear=clear, query=query, context=context}
