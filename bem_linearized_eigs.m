function bem_linearized_eigs(input_path, output_path, count, tol)
% Find near-zero corrections in A*v = -delta*B*v by shift-invert.
data = load(input_path, 'A', 'B');
factor = decomposition(data.A, 'lu');
n = size(data.A, 1);
operator = @(v) factor \ (-data.B * v);
options.tol = tol;
options.isreal = false;
options.issym = false;
[vectors, inverse_delta, flag] = eigs(operator, n, count, 'largestabs', options);
if flag ~= 0
    error('bem:NoConvergence', 'MATLAB eigs did not converge (flag %d).', flag);
end
delta = 1 ./ diag(inverse_delta);
save(output_path, 'delta', 'vectors', '-v7');
end
