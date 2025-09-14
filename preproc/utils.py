import numpy as np
from scipy.sparse import csr_matrix

def convert_samples_to_float32(audio : np.ndarray):
    if audio.dtype.name.startswith("int"):
        audio = audio / np.iinfo(audio.dtype).max  # normalize
    return audio.astype(np.float32)  # cast to float32

def multipitch_lists_to_sparse(pitches, velocities):
    """Converts a list of list of tuples (pitch and velocity) to a CSR sparse matrix.
    NOTE: chunked files must be flattened, as we store only a (N,pitches) matrix

    Args:
    pitches: A list of numpy arrays with pitch values (0-127)
    velocities: A list of numpy arrays with velocities (float)

    Returns:
    A CSR sparse matrix where the velocity is stored at the pitch position (col index)
    """
    row_ind = []
    col_ind = []  # np.empty(0, dtype=np.int32)
    data_val = []
    for i, (p_row, v_row) in enumerate(zip(pitches, velocities)):
        assert np.all(np.array(v_row) > 0.0)
        assert len(v_row) == len(p_row)
        row_ind.extend([i] * len(p_row))
        col_ind.extend(p_row.astype(int))  # np.vstack((col_ind, p_row))
        data_val.extend(v_row)
    return csr_matrix((data_val, (row_ind, col_ind)), shape=(len(pitches), max(col_ind)+1), dtype=np.uint8)

def multipitch_sparse_to_lists(sparse_matrix):
    """Converts a sparse matrix to a list of numpy arrays.
    NOTE: is stored flattened (N, pitches) and must be re-chunked into chunks, resulting in shape (len(audios), -1, pitches)

    Args:
    sparse_matrix: A sparse matrix where the value denotes the velocity and the position (col index) the pitch

    Returns:
    Two lists of arrays storing the pitches and velocities
    """
    # NOTE: iterating through CSR is somehow very slow, therefore we first convert to lil (which smh cannot be saved directly)
    # pitches = [row.indices for row in sparse_matrix]
    # velocities = [row.data for row in sparse_matrix]
    # return pitches, velocities

    lil = sparse_matrix.tolil()
    velocities = [np.array(l, dtype=np.float32) for l in lil.data]
    pitches = [np.array(l, dtype=np.float32) for l in lil.rows]
    return pitches, velocities