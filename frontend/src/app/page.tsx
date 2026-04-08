'use client';

import { useState, useRef, useEffect, useCallback } from 'react';
import axios from 'axios';
import {
  Send, Bot, User, Briefcase, Search, Building2, FileText, Bookmark,
  Sparkles, Brain, Wrench, Eye, CheckCircle2, ChevronDown, ChevronUp, X,
  Upload, Trash2,
} from 'lucide-react';

const API_URL = 'http://localhost:8000/api';

interface AgentStep {
  type: 'thought' | 'tool_call' | 'observation' | 'final_answer';
  content: string;
  tool_name?: string;
  tool_args?: Record<string, unknown>;
}

interface Message {
  role: 'user' | 'bot';
  content: string;
  steps?: AgentStep[];
  iterations?: number;
}

// ────────────────────────────────────────────────
// Suggested questions to bootstrap the user
// ────────────────────────────────────────────────
const SUGGESTIONS = [
  {
    label: 'Find Jobs',
    text: 'Find me Python developer jobs in Mumbai posted in the last month',
  },
  {
    label: 'Research Company',
    text: 'Tell me about Razorpay - culture, size, and recent news',
  },
  {
    label: 'Resume Match',
    text: 'I want a backend FastAPI role - is my saved resume a good fit?',
  },
  {
    label: 'Save Shortlist',
    text: 'Find 5 AI engineer remote jobs and save them to my shortlist',
  },
];

// ────────────────────────────────────────────────
// Main App
// ────────────────────────────────────────────────
export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [showResumeModal, setShowResumeModal] = useState(false);
  const [resumeText, setResumeText] = useState('');
  const [hasResume, setHasResume] = useState(false);
  const [resumeUploading, setResumeUploading] = useState(false);
  const [expandedSteps, setExpandedSteps] = useState<Set<number>>(new Set());

  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const resumeFileInputRef = useRef<HTMLInputElement>(null);

  // Auto-scroll on new messages
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  // Auto-resize textarea
  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  }, [input]);

  // Load saved resume on first mount
  useEffect(() => {
    axios.get(`${API_URL}/resume`).then(res => {
      const text = (res.data?.text ?? '').trim();
      setResumeText(text);
      setHasResume(!!text);
    }).catch(() => {
      setHasResume(false);
    });
  }, []);

  // ──────────────────────────────────────────────
  // Send a message to the agent
  // ──────────────────────────────────────────────
  const send = useCallback(async (text?: string) => {
    const message = (text ?? input).trim();
    if (!message || isLoading) return;

    setInput('');
    setMessages(prev => [...prev, { role: 'user', content: message }]);
    setIsLoading(true);

    try {
      const res = await axios.post(`${API_URL}/chat`, { message });
      setMessages(prev => [
        ...prev,
        {
          role: 'bot',
          content: res.data.answer,
          steps: res.data.steps,
          iterations: res.data.iterations,
        },
      ]);
    } catch (err) {
      const msg = (err instanceof Error ? err.message : 'Unknown error');
      setMessages(prev => [
        ...prev,
        {
          role: 'bot',
          content: `❌ Failed to reach the agent backend.\n\nError: ${msg}\n\nMake sure the backend is running on http://localhost:8001`,
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }, [input, isLoading]);

  // ──────────────────────────────────────────────
  // Save resume (text version)
  // ──────────────────────────────────────────────
  const saveResume = useCallback(async () => {
    try {
      await axios.post(`${API_URL}/resume`, { text: resumeText });
      setHasResume(!!resumeText.trim());
      setShowResumeModal(false);
    } catch {
      // ignore
    }
  }, [resumeText]);

  // ──────────────────────────────────────────────
  // Upload resume file (PDF or TXT)
  // ──────────────────────────────────────────────
  const handleResumeUpload = useCallback(async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setResumeUploading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await axios.post(`${API_URL}/resume/upload`, formData);
      // Refresh the resume text from the server so the textarea shows it
      const refreshed = await axios.get(`${API_URL}/resume`);
      setResumeText(refreshed.data?.text || '');
      setHasResume(true);
      // Optional toast: replace with a real toast lib if you want
      console.log(`Resume uploaded: ${res.data.char_count} chars`);
    } catch (err) {
      const msg = (err instanceof Error ? err.message : 'Upload failed');
      alert(`Failed to upload resume: ${msg}`);
    } finally {
      setResumeUploading(false);
      if (resumeFileInputRef.current) resumeFileInputRef.current.value = '';
    }
  }, []);

  // ──────────────────────────────────────────────
  // Delete saved resume
  // ──────────────────────────────────────────────
  const deleteResume = useCallback(async () => {
    if (!confirm('Delete the saved resume?')) return;
    try {
      await axios.delete(`${API_URL}/resume`);
      setResumeText('');
      setHasResume(false);
    } catch {
      // ignore
    }
  }, []);

  // Toggle reasoning step visibility for a message
  const toggleSteps = (idx: number) => {
    setExpandedSteps(prev => {
      const next = new Set(prev);
      if (next.has(idx)) next.delete(idx);
      else next.add(idx);
      return next;
    });
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  // ──────────────────────────────────────────────
  // Render
  // ──────────────────────────────────────────────
  return (
    <div className="app">
      {/* ─── Sidebar ─── */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="logo-row">
            <div className="logo-icon">
              <Briefcase size={22} />
            </div>
            <div className="logo-text">
              <h1>Job Search Agent</h1>
              <p>Powered by ReAct + Llama 3.3</p>
            </div>
          </div>
        </div>

        <div className="sidebar-section">
          <div className="section-title">Resume</div>
          <button className="btn primary" onClick={() => setShowResumeModal(true)}>
            <FileText size={16} />
            {hasResume ? 'Manage Resume' : 'Add Resume'}
          </button>
          {hasResume && (
            <div style={{
              marginTop: 8, fontSize: 11, color: 'var(--green)',
              display: 'flex', alignItems: 'center', gap: 6,
            }}>
              <CheckCircle2 size={12} />
              Resume loaded ({resumeText.length} chars)
            </div>
          )}
        </div>

        <div className="sidebar-section">
          <div className="section-title">Available Tools</div>
          <div className="tool-list">
            <div className="tool-item">
              <div className="tool-icon"><Search size={14} /></div>
              search_jobs
            </div>
            <div className="tool-item">
              <div className="tool-icon"><Sparkles size={14} /></div>
              web_search
            </div>
            <div className="tool-item">
              <div className="tool-icon"><Building2 size={14} /></div>
              get_company_info
            </div>
            <div className="tool-item">
              <div className="tool-icon"><FileText size={14} /></div>
              resume_match
            </div>
            <div className="tool-item">
              <div className="tool-icon"><Bookmark size={14} /></div>
              save_shortlist
            </div>
          </div>
        </div>

        <div className="sidebar-footer">
          Project 2 of Meet&apos;s AI Portfolio
        </div>
      </aside>

      {/* ─── Main chat ─── */}
      <main className="main">
        <header className="main-header">
          <h2>
            <span className="dot"></span>
            Agent Chat
          </h2>
        </header>

        <div className="messages">
          {messages.length === 0 && (
            <div className="welcome">
              <div className="icon"><Bot size={36} /></div>
              <h2>Your AI Job Search Agent</h2>
              <p>
                Ask me to find jobs, research companies, score your resume against
                a role, or shortlist opportunities. I&apos;ll reason step-by-step
                and call the right tools to help you.
              </p>
              <div className="suggestions">
                {SUGGESTIONS.map((s, i) => (
                  <button
                    key={i}
                    className="suggestion"
                    onClick={() => send(s.text)}
                  >
                    <span className="label">{s.label}</span>
                    {s.text}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((msg, i) => (
            <div key={i} className={`msg-row ${msg.role}`}>
              {msg.role === 'bot' && (
                <div className="avatar bot"><Bot size={18} /></div>
              )}
              <div style={{ maxWidth: '78%' }}>
                <div className={`bubble ${msg.role}`}>
                  {msg.content}
                </div>

                {/* Reasoning steps */}
                {msg.steps && msg.steps.length > 0 && (
                  <div className="steps-container">
                    <button
                      className="steps-toggle"
                      onClick={() => toggleSteps(i)}
                    >
                      {expandedSteps.has(i) ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                      Reasoning ({msg.steps.length} step{msg.steps.length === 1 ? '' : 's'},
                      {' '}{msg.iterations} iter)
                    </button>
                    {expandedSteps.has(i) && (
                      <div className="steps-list">
                        {msg.steps.map((step, j) => (
                          <StepRow key={j} step={step} />
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
              {msg.role === 'user' && (
                <div className="avatar user"><User size={18} /></div>
              )}
            </div>
          ))}

          {isLoading && (
            <div className="msg-row">
              <div className="avatar bot"><Bot size={18} /></div>
              <div className="bubble bot">
                <div className="typing">
                  <div className="dot"></div>
                  <div className="dot"></div>
                  <div className="dot"></div>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        <div className="input-area">
          <div className="input-row">
            <textarea
              ref={textareaRef}
              className="input"
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask the agent to find jobs, research companies, or match your resume..."
              disabled={isLoading}
            />
            <button
              className="send-btn"
              onClick={() => send()}
              disabled={isLoading || !input.trim()}
            >
              <Send size={18} />
            </button>
          </div>
          <div className="input-hint">
            The agent uses real APIs (JSearch, Tavily) and may take 5-15 seconds per query
          </div>
        </div>
      </main>

      {/* ─── Resume modal ─── */}
      {showResumeModal && (
        <div className="modal-backdrop" onClick={() => setShowResumeModal(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>{hasResume ? 'Manage Your Resume' : 'Add Your Resume'}</h3>
              <button className="icon-btn" onClick={() => setShowResumeModal(false)}>
                <X size={18} />
              </button>
            </div>
            <div className="modal-body">
              {/* Upload section - the primary path */}
              <div style={{
                padding: 18,
                background: 'rgba(59, 130, 246, 0.06)',
                border: '1.5px dashed rgba(59, 130, 246, 0.4)',
                borderRadius: 12,
                textAlign: 'center',
                marginBottom: 16,
              }}>
                <input
                  ref={resumeFileInputRef}
                  type="file"
                  accept=".pdf,.txt"
                  onChange={handleResumeUpload}
                  style={{ display: 'none' }}
                />
                <button
                  className="btn primary"
                  onClick={() => resumeFileInputRef.current?.click()}
                  disabled={resumeUploading}
                  style={{ width: 'auto', padding: '12px 24px' }}
                >
                  <Upload size={16} />
                  {resumeUploading ? 'Uploading...' : 'Upload PDF or TXT'}
                </button>
                <div style={{
                  marginTop: 10, fontSize: 11, color: 'var(--text-muted)',
                }}>
                  We&apos;ll extract the text automatically using PyMuPDF
                </div>
              </div>

              {/* OR divider */}
              <div style={{
                display: 'flex', alignItems: 'center', gap: 12,
                margin: '14px 0', fontSize: 11,
                color: 'var(--text-muted)', textTransform: 'uppercase',
                letterSpacing: 1,
              }}>
                <div style={{ flex: 1, height: 1, background: 'var(--border-soft)' }} />
                or paste text manually
                <div style={{ flex: 1, height: 1, background: 'var(--border-soft)' }} />
              </div>

              <textarea
                value={resumeText}
                onChange={(e) => setResumeText(e.target.value)}
                placeholder="Paste your resume text here..."
              />

              {hasResume && (
                <button
                  onClick={deleteResume}
                  style={{
                    marginTop: 12,
                    background: 'transparent',
                    border: '1px solid rgba(244, 63, 94, 0.3)',
                    color: 'var(--red)',
                    padding: '8px 14px',
                    borderRadius: 8,
                    fontSize: 12,
                    cursor: 'pointer',
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: 6,
                  }}
                >
                  <Trash2 size={12} /> Delete saved resume
                </button>
              )}
            </div>
            <div className="modal-footer">
              <button className="btn" onClick={() => setShowResumeModal(false)}>
                Close
              </button>
              <button className="btn primary" onClick={saveResume}>
                <CheckCircle2 size={16} /> Save Text
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

// ────────────────────────────────────────────────
// Step Row - shows one reasoning step
// ────────────────────────────────────────────────
function StepRow({ step }: { step: AgentStep }) {
  const icon = {
    thought: <Brain size={12} />,
    tool_call: <Wrench size={12} />,
    observation: <Eye size={12} />,
    final_answer: <CheckCircle2 size={12} />,
  }[step.type];

  const label = {
    thought: 'Thought',
    tool_call: 'Tool Call',
    observation: 'Observation',
    final_answer: 'Final Answer',
  }[step.type];

  return (
    <div className={`step ${step.type}`}>
      <div className="step-icon">{icon}</div>
      <div className="step-body">
        <div className="step-label">{label}</div>
        <div className="step-text">
          {step.type === 'tool_call' && step.tool_name ? (
            <>
              <code>{step.tool_name}</code>
              {step.tool_args && Object.keys(step.tool_args).length > 0 && (
                <>
                  {' '}
                  <span style={{ opacity: 0.7 }}>
                    {JSON.stringify(step.tool_args).slice(0, 120)}
                  </span>
                </>
              )}
            </>
          ) : (
            step.content
          )}
        </div>
      </div>
    </div>
  );
}
