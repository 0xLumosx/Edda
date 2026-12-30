export function Brand() {
  return (
    <span className="brand-name">
      <img src="/edda.svg" width={27} height={27} alt="" />
      Edda
    </span>
  );
}

export function PageLoading({ label }: { label?: string }) {
  const size = label ? 42 : 58;
  return (
    <div className={label ? 'page-loading' : 'page-loading page-loading--app'} role="status">
      <img src="/edda.svg" width={size} height={size} alt="" />
      {label ? <span>{label}</span> : <strong>Edda<span className="sr-only"> 正在加载</span></strong>}
      <span className="page-loading-track" aria-hidden="true" />
    </div>
  );
}
