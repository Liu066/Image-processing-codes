PRO Gram_Schmidt_Orthogonalization

  ; 初始化ENVI会话
  envi, /restore_base_save_files
  envi_batch_init, /no_status_window

  ; 读取图像文件
  filename = 'E:\0_Useful_code\5_orthogonal_test\等距抽8波段.img'
  envi_open_file, filename, r_fid=fid
  if (fid eq -1) then begin
    print, 'Error: Unable to open file.'
    return
  endif

  ; 获取图像信息
  envi_file_query, fid, dims=dims, ns=ns, nl=nl, nb=nb, pos=pos, data_type=data_type,interleave=interleave, offset=offset
  map_info=envi_get_map_info(fid=fid)
  print, 'Image Dimensions: ', ns, 'x', nl, ', Bands: ', nb
  
  ; 读取所有波段的数据
  data = fltarr(ns, nl, nb)
  for i = 0, nb - 1 do begin
    data[*, *, i]=envi_get_data(fid=fid, dims=dims, pos=i)
  endfor

  ; 初始化正交化后的数据存储
  orthogonal_data = fltarr(ns, nl, nb)

  ; Gram-Schmidt 正交化处理
  orthogonal_data[*, *, 0] = data[*, *, 0]  ; 第一个波段直接保留

  for i = 1, nb - 1 do begin
    ; 复制当前波段
    orthogonal_data[*, *, i] = data[*, *, i]

    ; 对所有先前的正交化波段做投影并消除相关性
    for j = 0, i - 1 do begin
      dot_product = total(orthogonal_data[*, *, j] * data[*, *, i])
      norm_square = total(orthogonal_data[*, *, j]^2)
      projection = dot_product / norm_square
      orthogonal_data[*, *, i] -= projection * orthogonal_data[*, *, j]
    endfor
  endfor

  ; 归一化每个波段 (可选，确保每个波段的模长为1,如果不需要归一化，则该部分的代码可以注释掉)
  for i = 0, nb - 1 do begin
    norm = sqrt(total(orthogonal_data[*, *, i]^2))
    if (norm ne 0) then orthogonal_data[*, *, i] /= norm
  endfor
  
  
  ; 保存正交化后的图像数据 
  output_filename = 'E:\0_Useful_code\5_orthogonal_test\WV_3_orthogonalized.img'
  
  envi_write_envi_file, orthogonal_data, out_name=output_filename, ns=ns, nl=nl, nb=nb,$
    dims=dims, data_type=data_type, interleave=interleave,$
    offset=offset, map_info=map_info

  print, 'Gram-Schmidt Orthogonalization complete. Output saved to: ', output_filename

  ; 关闭文件
  ;envi_close_file, fid

END
