using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace KakaoMobility.Replay
{
    /// <summary>
    /// Strict RFC-8259 JSON parser without external dependencies.
    /// Rejects NaN, Infinity, trailing garbage, and malformed tokens.
    /// </summary>
    public static class StrictJson
    {
        public static object Parse(string json)
        {
            if (string.IsNullOrWhiteSpace(json))
                throw new FormatException("Empty JSON input.");

            var parser = new Parser(json);
            object value = parser.ParseValue();
            parser.SkipWhitespace();
            if (!parser.IsAtEnd)
                throw new FormatException($"Unexpected trailing character at index {parser.Index}.");
            return value;
        }

        public static Dictionary<string, object> ParseObject(string json)
        {
            object parsed = Parse(json);
            if (parsed is Dictionary<string, object> dict)
                return dict;
            throw new FormatException("Expected JSON object at root.");
        }

        private sealed class Parser
        {
            private readonly string _src;
            public int Index { get; private set; }
            public bool IsAtEnd => Index >= _src.Length;

            public Parser(string src)
            {
                _src = src;
                Index = 0;
            }

            public void SkipWhitespace()
            {
                while (Index < _src.Length && char.IsWhiteSpace(_src[Index]))
                    Index++;
            }

            public object ParseValue()
            {
                SkipWhitespace();
                if (IsAtEnd)
                    throw new FormatException("Unexpected end of JSON.");

                char c = _src[Index];
                return c switch
                {
                    '{' => ParseObjectInternal(),
                    '[' => ParseArrayInternal(),
                    '"' => ParseString(),
                    't' => ParseLiteral("true", true),
                    'f' => ParseLiteral("false", false),
                    'n' => ParseLiteral("null", null),
                    '-' or (>= '0' and <= '9') => ParseNumber(),
                    _ => throw new FormatException($"Unexpected token '{c}' at index {Index}.")
                };
            }

            private Dictionary<string, object> ParseObjectInternal()
            {
                Expect('{');
                var dict = new Dictionary<string, object>(StringComparer.Ordinal);
                SkipWhitespace();
                if (Peek('}'))
                {
                    Index++;
                    return dict;
                }

                while (true)
                {
                    SkipWhitespace();
                    if (!Peek('"'))
                        throw new FormatException($"Expected string key at index {Index}.");
                    string key = ParseString();
                    SkipWhitespace();
                    Expect(':');
                    object val = ParseValue();
                    dict[key] = val;
                    SkipWhitespace();
                    if (Peek('}'))
                    {
                        Index++;
                        break;
                    }
                    Expect(',');
                }
                return dict;
            }

            private List<object> ParseArrayInternal()
            {
                Expect('[');
                var list = new List<object>();
                SkipWhitespace();
                if (Peek(']'))
                {
                    Index++;
                    return list;
                }

                while (true)
                {
                    list.Add(ParseValue());
                    SkipWhitespace();
                    if (Peek(']'))
                    {
                        Index++;
                        break;
                    }
                    Expect(',');
                }
                return list;
            }

            private string ParseString()
            {
                Expect('"');
                var sb = new StringBuilder();
                while (!IsAtEnd)
                {
                    char c = _src[Index++];
                    if (c == '"')
                        return sb.ToString();
                    if (c == '\\')
                    {
                        if (IsAtEnd) throw new FormatException("Unterminated escape sequence.");
                        char esc = _src[Index++];
                        switch (esc)
                        {
                            case '"': sb.Append('"'); break;
                            case '\\': sb.Append('\\'); break;
                            case '/': sb.Append('/'); break;
                            case 'b': sb.Append('\b'); break;
                            case 'f': sb.Append('\f'); break;
                            case 'n': sb.Append('\n'); break;
                            case 'r': sb.Append('\r'); break;
                            case 't': sb.Append('\t'); break;
                            case 'u':
                                if (Index + 4 > _src.Length)
                                    throw new FormatException("Incomplete \\u escape.");
                                string hex = _src.Substring(Index, 4);
                                if (!int.TryParse(hex, NumberStyles.HexNumber, CultureInfo.InvariantCulture, out int code))
                                    throw new FormatException($"Invalid \\u escape: {hex}");
                                sb.Append((char)code);
                                Index += 4;
                                break;
                            default:
                                throw new FormatException($"Invalid escape '\\{esc}'.");
                        }
                    }
                    else
                    {
                        if (c < 0x20)
                            throw new FormatException("Unescaped control char in JSON string.");
                        sb.Append(c);
                    }
                }
                throw new FormatException("Unterminated JSON string.");
            }

            private object ParseLiteral(string literal, object result)
            {
                if (Index + literal.Length > _src.Length ||
                    string.CompareOrdinal(_src, Index, literal, 0, literal.Length) != 0)
                {
                    throw new FormatException($"Invalid token at index {Index}.");
                }
                Index += literal.Length;
                return result;
            }

            private object ParseNumber()
            {
                int start = Index;
                if (_src[Index] == '-') Index++;
                if (IsAtEnd || !char.IsDigit(_src[Index]))
                    throw new FormatException($"Invalid number at index {start}.");
                while (!IsAtEnd && char.IsDigit(_src[Index])) Index++;

                bool isFloat = false;
                if (!IsAtEnd && _src[Index] == '.')
                {
                    isFloat = true;
                    Index++;
                    if (IsAtEnd || !char.IsDigit(_src[Index]))
                        throw new FormatException($"Invalid fraction at index {Index}.");
                    while (!IsAtEnd && char.IsDigit(_src[Index])) Index++;
                }
                if (!IsAtEnd && (_src[Index] == 'e' || _src[Index] == 'E'))
                {
                    isFloat = true;
                    Index++;
                    if (!IsAtEnd && (_src[Index] == '+' || _src[Index] == '-')) Index++;
                    if (IsAtEnd || !char.IsDigit(_src[Index]))
                        throw new FormatException($"Invalid exponent at index {Index}.");
                    while (!IsAtEnd && char.IsDigit(_src[Index])) Index++;
                }

                string token = _src.Substring(start, Index - start);
                if (!isFloat && long.TryParse(token, NumberStyles.Integer, CultureInfo.InvariantCulture, out long lVal))
                    return lVal;

                if (!double.TryParse(token, NumberStyles.Float, CultureInfo.InvariantCulture, out double dVal) ||
                    double.IsNaN(dVal) || double.IsInfinity(dVal))
                {
                    throw new FormatException($"Non-finite or invalid number: {token}");
                }
                return dVal;
            }

            private void Expect(char expected)
            {
                if (IsAtEnd || _src[Index] != expected)
                    throw new FormatException($"Expected '{expected}' at index {Index}.");
                Index++;
            }

            private bool Peek(char expected) => !IsAtEnd && _src[Index] == expected;
        }
    }
}
