import { Component, type ErrorInfo, type ReactNode } from 'react';

interface ErrorBoundaryProps {
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'An unexpected error occurred in the media processing view.',
    };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('LipPhoneme caught error:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="mx-auto my-8 max-w-lg rounded-md border border-rose-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">
            Video or Model Processing Interrupted
          </h2>
          <p className="mt-2 font-mono text-xs text-rose-700">{this.state.message}</p>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="mt-4 rounded bg-slate-900 px-4 py-2 text-xs font-medium text-white hover:bg-slate-800"
          >
            Recover Workbench
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
