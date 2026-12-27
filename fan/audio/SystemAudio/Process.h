typedef void(*ResultFramesCB_t)(
  Process_t *,
  f32_t */* samples */,
  uint32_t /* sample amount */
);
ResultFramesCB_t ResultFramesCB = [](Process_t *, f32_t *, uint32_t){};

TH_mutex_t PlayInfoListMutex;
_PlayInfoList_t PlayInfoList;
SoundPlayUnique_t PlayInfoListUnique = 0;

uint32_t GroupAmount = 0;
struct _Group_t {
  _PlayInfoList_NodeReference_t FirstReference;
  _PlayInfoList_NodeReference_t LastReference;
}*GroupList = nullptr;

struct _Play_t {
  _PlayInfoList_NodeReference_t Reference;
};
VEC_t PlayList;

TH_mutex_t MessageQueueListMutex;
VEC_t MessageQueueList;

_DecoderList_t DecoderList[_constants::Opus::SupportedChannels];

_CacheList_t CacheList;

/* noise induced hearing loss */
struct nihl_t{
  f32_t LossDivision = 1;
  f32_t LossDivisionMax = 1;
  f32_t LossTime = 0;
  f32_t CurrentDivision = 1;
  static constexpr f32_t MaxLossTime = 1;
  void c(){ // calculate
    f32_t n = LossTime / MaxLossTime;
    LossDivision = (LossDivisionMax - 1) * n + 1;
  }
}nihl;

sint32_t Open() {
  TH_mutex_init(&this->PlayInfoListMutex);
  this->PlayInfoList.Open();

  VEC_init(&this->PlayList, sizeof(_Play_t), A_resize);

  TH_mutex_init(&this->MessageQueueListMutex);
  VEC_init(&this->MessageQueueList, sizeof(_Message_t), A_resize);

  for(uint32_t Channel = 0; Channel < _constants::Opus::SupportedChannels; Channel++){
    uint32_t size = sizeof(_DecoderHead_t);
    size += opus_decoder_get_size(Channel + 1);
    _DecoderList_t *dl = &this->DecoderList[Channel];
    dl->Open(size);
    for(uint32_t i = 0; i < _constants::Opus::CacheDecoderPerChannel; i++){
      _DecoderList_NodeReference_t r = dl->NewNodeLast();

      auto DecoderHead = (_DecoderHead_t *)(*dl)[r];
      DecoderHead->CacheID = _CacheList_gnric();

      OpusDecoder *od = (OpusDecoder *)&DecoderHead[1];
      int re = opus_decoder_init(od, 48000, Channel + 1);
      if(re != OPUS_OK){
        fan::throw_error("opus_decoder_init");
      }
    }
  }

  this->CacheList.Open();
  for(uint32_t i = 0; i < _constants::Opus::CacheSegmentAmount; i++){
    _CacheList_NodeReference_t r = this->CacheList.NewNodeLast();
    auto Cache = &this->CacheList[r];
    Cache->SegmentID = (_SegmentID_t)-1;
    Cache->DecoderID.sic();
  }

  return 0;
}
void Close() {
  this->PlayInfoList.Close();
  A_resize(this->GroupList, 0);
  VEC_free(&this->PlayList);
  VEC_free(&this->MessageQueueList);
}

void _DecodeCopy(
  uint8_t ChannelAmount,
  f32_t *F2_20,
  f32_t *Output
){
  switch(ChannelAmount){
    case 1:{
      /* need manuel interleave */
      for(uint32_t i = 0; i < _constants::Opus::SegmentFrameAmount20; i++){
        Output[i * 2 + 0] = F2_20[i];
        Output[i * 2 + 1] = F2_20[i];
      }
      break;
    }
    case 2:{
      __builtin_memcpy(
        Output,
        F2_20,
        _constants::Opus::SegmentFrameAmount20 * 2 * sizeof(f32_t));
      break;
    }
  }
}

_CacheID_t _GetCacheID(_piece_t *_piece, _SegmentID_t SegmentID){
  _CacheID_t clid = this->CacheList.GetNodeLast();
  auto Cache = &this->CacheList[clid];
  if(Cache->SegmentID != (_SegmentID_t)-1){
    Cache->_piece->SACSegment[Cache->SegmentID].CacheID = _CacheList_gnric();
    _DecoderID_t dlid = Cache->DecoderID;
    if(_DecoderList_inric(dlid) == false){
      _DecoderList_t *dl = &this->DecoderList[Cache->_piece->ChannelAmount - 1];
      _DecoderHead_t *DecoderHead = (_DecoderHead_t *)(*dl)[dlid];
      DecoderHead->CacheID = _CacheList_gnric();
      dl->ReLinkAsLast(dlid);
    }
  }
  Cache->_piece = _piece;
  Cache->SegmentID = SegmentID;
  _piece->SACSegment[SegmentID].CacheID = clid;
  return clid;
}

void _WarmUpDecoder(_piece_t *_piece, _SegmentID_t SegmentID, OpusDecoder *od){
  opus_decoder_ctl(od, OPUS_RESET_STATE);

  _SegmentID_t fsid = SegmentID - _constants::Opus::DecoderWarmUpAmount;
  if(SegmentID < _constants::Opus::DecoderWarmUpAmount){
    fsid = 0;
  }

  while(fsid != SegmentID){
    auto SACSegment = &_piece->SACSegment[fsid];

    f32_t F2_20[_constants::Opus::SegmentFrameAmount20 * 5 * 2];
    sint32_t oerr = opus_decode_float(
      od,
      &_piece->SACData[SACSegment->Offset],
      SACSegment->Size,
      F2_20,
      _constants::Opus::SegmentFrameAmount20 * 5,
      0);

    if(oerr != _constants::Opus::SegmentFrameAmount20){
      fan::throw_error("help", oerr);
    }

    fsid++;
  }
}

_DecoderID_t _GetDecoderID(_piece_t *_piece, _SegmentID_t SegmentID){
  _DecoderList_t *DecoderList = &this->DecoderList[_piece->ChannelAmount - 1];

  if(SegmentID != 0){
    auto pCacheID = _piece->SACSegment[SegmentID - 1].CacheID;
    if(_CacheList_inric(pCacheID) == false){
      auto pCache = &this->CacheList[pCacheID];
      _DecoderID_t DecoderID = pCache->DecoderID;
      if(_DecoderList_inric(DecoderID) == false){
        pCache->DecoderID = _DecoderList_gnric();
        return DecoderID;
      }
    }
  }

  _DecoderID_t DecoderID = DecoderList->GetNodeLast();

  _DecoderHead_t *DecoderHead = (_DecoderHead_t *)(*DecoderList)[DecoderID];

  _CacheID_t dclid = DecoderHead->CacheID;
  if(_CacheList_inric(dclid) == false){
    auto dCache = &this->CacheList[dclid];
    dCache->DecoderID = _DecoderList_gnric();
  }

  OpusDecoder *od = (OpusDecoder *)&DecoderHead[1];

  this->_WarmUpDecoder(_piece, SegmentID, od);

  return DecoderID;
}

void
_LinkDecoderCache(
  _DecoderList_t *DecoderList,
  _DecoderID_t DecoderID,
  _CacheID_t CacheID
){
  _DecoderHead_t *DecoderHead = (_DecoderHead_t *)(*DecoderList)[DecoderID];
  DecoderHead->CacheID = CacheID;
  auto Cache = &this->CacheList[CacheID];
  Cache->DecoderID = DecoderID;
}

void _DecodeSegment(_piece_t *_piece, _SegmentID_t SegmentID){
  _DecoderList_t *DecoderList = &this->DecoderList[_piece->ChannelAmount - 1];

  _DecoderID_t DecoderID = this->_GetDecoderID(_piece, SegmentID);
  DecoderList->ReLinkAsFirst(DecoderID);

  _CacheID_t CacheID = this->_GetCacheID(_piece, SegmentID);

  this->_LinkDecoderCache(DecoderList, DecoderID, CacheID);

  OpusDecoder *od = (OpusDecoder *)&((_DecoderHead_t *)(*DecoderList)[DecoderID])[1];

  auto SACSegment = &_piece->SACSegment[SegmentID];

  f32_t F2_20[_constants::Opus::SegmentFrameAmount20 * 5 * 2];
  sint32_t oerr = opus_decode_float(
    od,
    &_piece->SACData[SACSegment->Offset],
    SACSegment->Size,
    F2_20,
    _constants::Opus::SegmentFrameAmount20 * 5,
    0);

  if(oerr != _constants::Opus::SegmentFrameAmount20){
    fan::throw_error("help", oerr);
  }

  auto Cache = &this->CacheList[CacheID];
  _DecodeCopy(_piece->ChannelAmount, F2_20, Cache->Samples);
}

void _GetFrames(_piece_t *_piece, uint64_t Offset, f32_t **FramePointer, uint32_t *FrameAmount) {
  Offset += _piece->BeginCut;
  _SegmentID_t SegmentID = Offset / _constants::FrameCacheAmount;
  uint32_t PieceCacheMod = Offset % _constants::FrameCacheAmount;
  auto CacheID = &_piece->SACSegment[SegmentID].CacheID;
  if(CacheID->iic() == true){
    _DecodeSegment(_piece, SegmentID);
  }
  this->CacheList.ReLinkAsFirst(*CacheID);
  auto Cache = &this->CacheList[*CacheID];
  *FramePointer = &Cache->Samples[PieceCacheMod * _constants::ChannelAmount];
  *FrameAmount = _constants::FrameCacheAmount - PieceCacheMod;
}

void _CloseStream(_stream_t* _stream) {
  delete _stream;
}

void _ClosePiece(_piece_t *_piece){
  for(uint32_t i = 0; i < _piece->TotalSegments; i++){
    auto SACSegment = &_piece->SACSegment[i];
    if(SACSegment->CacheID.iic() == true){
      continue;
    }
    auto Cache = &CacheList[SACSegment->CacheID];
    Cache->SegmentID = (_SegmentID_t)-1;
    _DecoderID_t dlid = Cache->DecoderID;
    Cache->DecoderID.sic();
    CacheList.ReLinkAsLast(SACSegment->CacheID);
    if(dlid.iic() == true){
      continue;
    }
    _DecoderList_t *dl = &DecoderList[_piece->ChannelAmount - 1];
    auto DecoderHead = (_DecoderHead_t *)(*dl)[dlid];
    DecoderHead->CacheID.sic();
    dl->ReLinkAsLast(dlid);
  }
  A_resize(_piece->SACSegment, 0);
  switch(_piece->StoreType){
    case _piece_t::StoreType_t::normal:{
      A_resize(_piece->SACData, 0);
      break;
    }
    case _piece_t::StoreType_t::nonsimu:{
      // IO_munmap TODO
      break;
    }
  }
  delete _piece;
}

void _AddSoundToPlay(_PlayInfoList_NodeReference_t PlayInfoReference) {
  VEC_handle0(&this->PlayList, 1);
  uint32_t PlayID = this->PlayList.Current - 1;
  auto Play = &((_Play_t *)this->PlayList.ptr)[PlayID];
  Play->Reference = PlayInfoReference;
  auto PlayInfo = &this->PlayInfoList[PlayInfoReference];
  #if FAN_DEBUG >= 0
    if (PlayInfo->PlayID != (uint32_t)-1) {
      /* trying play sound that already playing */
      fan::throw_error("FAN_DEBUG");
    }
  #endif
  PlayInfo->PlayID = PlayID;
}
void
_RemoveFromPlayList
(
  uint32_t PlayID
){
  /* super fast remove */
  ((_Play_t *)this->PlayList.ptr)[PlayID] = ((_Play_t *)this->PlayList.ptr)[--this->PlayList.Current];

  /* moved one needs update */
  _PlayInfoList_NodeReference_t PlayInfoReference = ((_Play_t *)this->PlayList.ptr)[PlayID].Reference;
  auto PlayInfo = &this->PlayInfoList[PlayInfoReference];
  PlayInfo->PlayID = PlayID;
}
void
_RemoveFromPlayInfoList
(
  _PlayInfoList_NodeReference_t PlayInfoReference,
  const PropertiesSoundStop_t *Properties
){
  auto PlayInfo = &PlayInfoList[PlayInfoReference];
  if (PlayInfo->PlayID == (uint32_t)-1) {
    /* properties are ignored */
    goto gt_RemovePlayInfo;
  }
  else {
    auto PlayInfo = &PlayInfoList[PlayInfoReference];
    if (Properties->FadeOutTo != 0) {
      PropertiesSoundPlay_t* PropertiesPlay = &PlayInfo->properties;
      if (PropertiesPlay->Flags.FadeIn) {
        PropertiesPlay->Flags.FadeIn = false;
        PropertiesPlay->Flags.FadeOut = true;
        f32_t CurrentVolume = PropertiesPlay->FadeFrom / PropertiesPlay->FadeTo;
        PropertiesPlay->FadeTo = Properties->FadeOutTo;
        PropertiesPlay->FadeFrom = ((f32_t)1 - CurrentVolume) * PropertiesPlay->FadeTo;
      }
      else if (!PropertiesPlay->Flags.FadeOut) { // a second stop doesn't start the fade over
        PropertiesPlay->FadeFrom = 0;
        PropertiesPlay->FadeTo = Properties->FadeOutTo;
        PropertiesPlay->Flags.FadeOut = true;
      }
    }
    else {
      _RemoveFromPlayList(PlayInfo->PlayID);
      goto gt_RemovePlayInfo;
    }
  }
  return;
gt_RemovePlayInfo:
  if (PlayInfo->PlayType == 0) { // piece
    if (--PlayInfo->_piece->ReferenceCount == 0) {
      if (PlayInfo->_piece->WantClose == true) {
        _ClosePiece(PlayInfo->_piece);
      }
    }
  }
  else if (PlayInfo->PlayType == 1) {
    if (--PlayInfo->_stream->ReferenceCount == 0) {
      if (PlayInfo->_stream->WantClose == true) {
        _CloseStream(PlayInfo->_stream);
      }
    }
  }
  
  TH_lock(&PlayInfoListMutex);
  PlayInfoList.unlrec(PlayInfoReference);
  TH_unlock(&PlayInfoListMutex);
}

void _DataCallback(f32_t *Output) {
  if (this->MessageQueueList.Current) {
    TH_lock(&this->MessageQueueListMutex);
    for (uint32_t i = 0; i < this->MessageQueueList.Current; i++) {
      _Message_t* Message = &((_Message_t*)this->MessageQueueList.ptr)[i];
      switch (Message->Type) {
        case _MessageType_t::SoundPlay: {
          auto PlayInfo = &PlayInfoList[Message->Data.SoundPlay.PlayInfoReference];
          if (PlayInfo->PlayType == 0) {
            ++PlayInfo->_piece->ReferenceCount;
          } else if (PlayInfo->PlayType == 1) {
            ++PlayInfo->_stream->ReferenceCount;
          }
          PlayInfo->Started = true;
          this->_AddSoundToPlay(Message->Data.SoundPlay.PlayInfoReference);
          break;
        }
        case _MessageType_t::SoundStop: {
          auto &SoundPlayID = Message->Data.SoundStop.SoundPlayID;
          auto &nr = SoundPlayID.nr;
          if(PlayInfoList.inri(nr) == true){ break; }
          if(PlayInfoList.IsNRSentinel(nr) == true){ break; }
          if(PlayInfoList.IsNodeReferenceRecycled(nr) == true){ break; }
          auto &node = PlayInfoList[nr];
          if(node.unique != SoundPlayID.unique){ break; }
          this->_RemoveFromPlayInfoList(nr, &Message->Data.SoundStop.Properties);
          break;
        }
        case _MessageType_t::PauseGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex);
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            if (PlayInfoNode->data.PlayID != (uint32_t)-1) {
              this->_RemoveFromPlayList(PlayInfoNode->data.PlayID);
              PlayInfoNode->data.PlayID = (uint32_t)-1;
            }
            PlayInfoReference = PlayInfoNode->NextNodeReference;
          }
          break;
        }
        case _MessageType_t::ResumeGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex);
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            // the ones not started yet get added by their own message
            if (PlayInfoNode->data.Started && PlayInfoNode->data.PlayID == (uint32_t)-1) {
              this->_AddSoundToPlay(PlayInfoReference);
            }
            PlayInfoReference = PlayInfoNode->NextNodeReference;
          }
          break;
        }
        case _MessageType_t::StopGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex); // removing locks it
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            auto NextReference = PlayInfoNode->NextNodeReference;
            if (PlayInfoNode->data.Started) { // the others were played after this stop
              PropertiesSoundStop_t Properties;
              this->_RemoveFromPlayInfoList(PlayInfoReference, &Properties);
            }
            PlayInfoReference = NextReference;
          }
          break;
        }
        case _MessageType_t::ClosePiece: {
          auto _piece = Message->Data.ClosePiece._piece;
          if(_piece->ReferenceCount != 0){
            _piece->WantClose = true;
          } else {
            _ClosePiece(_piece);
          }
          break;
        }
      }
    }
    this->MessageQueueList.Current = 0;
    TH_unlock(&this->MessageQueueListMutex);
  }

  for (uint32_t PlayID = 0; PlayID < this->PlayList.Current;) {
    _Play_t *Play = &((_Play_t *)this->PlayList.ptr)[PlayID];
    _PlayInfoList_NodeReference_t PlayInfoReference = Play->Reference;
    auto PlayInfo = &this->PlayInfoList[PlayInfoReference];
    PropertiesSoundPlay_t *Properties = &PlayInfo->properties;
    uint32_t OutputIndex = 0;
    uint32_t CanBeReadFrameCount;
    struct {
      f32_t FadePerFrame;
    }CalculatedVariables;

    if (PlayInfo->PlayType == 1) { // STREAM
      auto _stream = PlayInfo->_stream;
    gt_ReOffset_stream:
      CanBeReadFrameCount = _stream->GetFrameAmount() - PlayInfo->offset;
      if (CanBeReadFrameCount > _constants::CallFrameCount - OutputIndex) {
        CanBeReadFrameCount = _constants::CallFrameCount - OutputIndex;
      }

      if (Properties->Flags.FadeIn || Properties->Flags.FadeOut) {
        f32_t TotalFade = Properties->FadeTo - Properties->FadeFrom;
        f32_t CurrentFadeTime = (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
        if (TotalFade < CurrentFadeTime) {
          CanBeReadFrameCount = TotalFade * _constants::opus_decode_sample_rate;
          if (CanBeReadFrameCount == 0) {
            if(Properties->Flags.FadeIn == true){
              Properties->Flags.FadeIn = false;
            } else if(Properties->Flags.FadeOut == true){
              PropertiesSoundStop_t PropertiesSoundStop;
              this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
              continue;
            }
          }
        }
        CalculatedVariables.FadePerFrame = (f32_t)1 / (Properties->FadeTo * _constants::opus_decode_sample_rate);
      }

      f32_t temp_out[_constants::CallFrameCount * _constants::ChannelAmount] = {0};
      _stream->buffer_end_cb(this, temp_out, CanBeReadFrameCount, PlayInfo->offset);

      if (Properties->Flags.FadeIn) {
        f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
        for (uint32_t i = 0; i < CanBeReadFrameCount; i++) {
          for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
            ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += temp_out[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
          }
          CurrentVolume += CalculatedVariables.FadePerFrame;
        }
        Properties->FadeFrom += (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
      } else if (Properties->Flags.FadeOut) {
        f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
        CurrentVolume = (f32_t)1 - CurrentVolume;
        for (uint32_t i = 0; i < CanBeReadFrameCount; i++) {
          for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
            ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += temp_out[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
          }
          CurrentVolume -= CalculatedVariables.FadePerFrame;
        }
        Properties->FadeFrom += (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
      } else {
        for (uint32_t i = 0; i < CanBeReadFrameCount * _constants::ChannelAmount; i++) {
          ((f32_t*)Output)[OutputIndex * _constants::ChannelAmount + i] += temp_out[i];
        }
      }

      PlayInfo->offset += CanBeReadFrameCount;
      OutputIndex += CanBeReadFrameCount;

      #define JumpIfNeeded_stream() \
        if(OutputIndex != _constants::CallFrameCount) { goto gt_ReOffset_stream; }

      if (PlayInfo->offset == _stream->GetFrameAmount()) {
        if (Properties->Flags.Loop == true) {
          PlayInfo->offset = 0;
        } else {
          PropertiesSoundStop_t PropertiesSoundStop;
          this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
          continue;
        }
      }

      if (Properties->Flags.FadeIn) {
        if (Properties->FadeFrom >= Properties->FadeTo) {
          Properties->Flags.FadeIn = false;
        }
        JumpIfNeeded_stream();
      } else if (Properties->Flags.FadeOut) {
        if (Properties->FadeFrom >= Properties->FadeTo) {
          PropertiesSoundStop_t PropertiesSoundStop;
          this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
          continue;
        }
        JumpIfNeeded_stream();
      } else {
        JumpIfNeeded_stream();
      }
      #undef JumpIfNeeded_stream
      
      PlayID++;
      continue;
    }

    // PIECE
    auto _piece = PlayInfo->_piece;
  gt_ReOffset:
    CanBeReadFrameCount = _piece->GetFrameAmount() - PlayInfo->offset;
    if (CanBeReadFrameCount > _constants::CallFrameCount - OutputIndex) {
      CanBeReadFrameCount = _constants::CallFrameCount - OutputIndex;
    }
    if (Properties->Flags.FadeIn || Properties->Flags.FadeOut) {
      f32_t TotalFade = Properties->FadeTo - Properties->FadeFrom;
      f32_t CurrentFadeTime = (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
      if (TotalFade < CurrentFadeTime) {
        CanBeReadFrameCount = TotalFade * _constants::opus_decode_sample_rate;
        if (CanBeReadFrameCount == 0) {
          if(Properties->Flags.FadeIn == true){
            Properties->Flags.FadeIn = false;
          }
          else if(Properties->Flags.FadeOut == true){
            PropertiesSoundStop_t PropertiesSoundStop;
            this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
            continue;
          }
        }
      }
      CalculatedVariables.FadePerFrame = (f32_t)1 / (Properties->FadeTo * _constants::opus_decode_sample_rate);
    }
    while (CanBeReadFrameCount != 0) {
      f32_t* FrameCachePointer;
      uint32_t FrameCacheAmount;
      this->_GetFrames(
        _piece,
        PlayInfo->offset,
        &FrameCachePointer,
        &FrameCacheAmount);
      if (FrameCacheAmount > CanBeReadFrameCount) {
        FrameCacheAmount = CanBeReadFrameCount;
      }
      if (Properties->Flags.FadeIn) {
        f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
        for (uint32_t i = 0; i < FrameCacheAmount; i++) {
          for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
            ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += FrameCachePointer[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
          }
          CurrentVolume += CalculatedVariables.FadePerFrame;
        }
        Properties->FadeFrom += (f32_t)FrameCacheAmount / _constants::opus_decode_sample_rate;
      }
      else if (Properties->Flags.FadeOut) {
        f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
        CurrentVolume = (f32_t)1 - CurrentVolume;
        for (uint32_t i = 0; i < FrameCacheAmount; i++) {
          for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
            ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += FrameCachePointer[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
          }
          CurrentVolume -= CalculatedVariables.FadePerFrame;
        }
        Properties->FadeFrom += (f32_t)FrameCacheAmount / _constants::opus_decode_sample_rate;
      }
      else {
        std::vector<f32_t> temporary_audio(std::size_t(FrameCacheAmount * _constants::ChannelAmount));
        std::memcpy(temporary_audio.data(), FrameCachePointer, FrameCacheAmount* _constants::ChannelAmount*sizeof(f32_t));
        _piece->buffer_end_cb(this, _piece, PlayInfoReference.NRI, temporary_audio.data(), FrameCacheAmount);
        std::transform(
          &temporary_audio.data()[0],
          &temporary_audio.data()[FrameCacheAmount * _constants::ChannelAmount],
          &((f32_t*)Output)[OutputIndex * _constants::ChannelAmount],
          &((f32_t*)Output)[OutputIndex * _constants::ChannelAmount],
          std::plus<f32_t>{});
      }
      PlayInfo->offset += FrameCacheAmount;
      OutputIndex += FrameCacheAmount;
      CanBeReadFrameCount -= FrameCacheAmount;
    }

    #define JumpIfNeeded() \
      if(OutputIndex != _constants::CallFrameCount) { goto gt_ReOffset; }

    if (PlayInfo->offset == _piece->GetFrameAmount()) {
      if (Properties->Flags.Loop == true) {
        PlayInfo->offset = 0;
      }
      else {
        PropertiesSoundStop_t PropertiesSoundStop;
        this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
        continue;
      }
    }
    if (Properties->Flags.FadeIn) {
      if (Properties->FadeFrom >= Properties->FadeTo) {
        Properties->Flags.FadeIn = false;
      }
      JumpIfNeeded();
    }
    else if (Properties->Flags.FadeOut) {
      if (Properties->FadeFrom >= Properties->FadeTo) {
        PropertiesSoundStop_t PropertiesSoundStop;
        this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
        continue;
      }
      JumpIfNeeded();
    }
    else{
      JumpIfNeeded();
    }

    #undef JumpIfNeeded

    PlayID++;
  }

  {
    f32_t biggest = 0;
    for(uint32_t i = 0; i < _constants::CallFrameCount * _constants::ChannelAmount; i++){
      f32_t s = std::abs(Output[i]);
      if(s > biggest){
        biggest = s;
      }
    }
    nihl.c();
    if(biggest >= nihl.LossDivision){
      nihl.LossDivisionMax = biggest;
      nihl.LossTime = nihl.MaxLossTime;
      nihl.c();
    }
    nihl.LossTime = std::max(nihl.LossTime - _constants::DataCallbackTime, (decltype(nihl.LossTime))0);
    
    for(uint32_t i = 0; i < _constants::CallFrameCount; i++){
      nihl.CurrentDivision += (nihl.LossDivision - nihl.CurrentDivision) * 0.005f;
      for(uint32_t c = 0; c < _constants::ChannelAmount; c++){
        uint32_t idx = i * _constants::ChannelAmount + c;
        Output[idx] = std::tanh(Output[idx] / std::max(1.0f, nihl.CurrentDivision));
      }
    }
  }

  ResultFramesCB(this, Output, _constants::CallFrameCount);
}

void _DataCallbackPcm(f32_t *Output) {
  if (this->MessageQueueList.Current) {
    TH_lock(&this->MessageQueueListMutex);
    for (uint32_t i = 0; i < this->MessageQueueList.Current; i++) {
      _Message_t* Message = &((_Message_t*)this->MessageQueueList.ptr)[i];
      switch (Message->Type) {
        case _MessageType_t::SoundPlay: {
          auto PlayInfo = &PlayInfoList[Message->Data.SoundPlay.PlayInfoReference];
          ++PlayInfo->_stream->ReferenceCount;
          PlayInfo->Started = true;
          this->_AddSoundToPlay(Message->Data.SoundPlay.PlayInfoReference);
          break;
        }
        case _MessageType_t::SoundStop: {
          auto &SoundPlayID = Message->Data.SoundStop.SoundPlayID;
          auto &nr = SoundPlayID.nr;
          if(PlayInfoList.inri(nr) == true){
            break;
          }
          if(PlayInfoList.IsNRSentinel(nr) == true){
            break;
          }
          if(PlayInfoList.IsNodeReferenceRecycled(nr) == true){
            break;
          }
          auto &node = PlayInfoList[nr];
          if(node.unique != SoundPlayID.unique){
            break;
          }
          this->_RemoveFromPlayInfoList(nr, &Message->Data.SoundStop.Properties);
          break;
        }
        case _MessageType_t::PauseGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex);
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            if (PlayInfoNode->data.PlayID != (uint32_t)-1) {
              this->_RemoveFromPlayList(PlayInfoNode->data.PlayID);
              PlayInfoNode->data.PlayID = (uint32_t)-1;
            }
            PlayInfoReference = PlayInfoNode->NextNodeReference;
          }
          break;
        }
        case _MessageType_t::ResumeGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex);
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            // the ones not started yet get added by their own message
            if (PlayInfoNode->data.Started && PlayInfoNode->data.PlayID == (uint32_t)-1) {
              this->_AddSoundToPlay(PlayInfoReference);
            }
            PlayInfoReference = PlayInfoNode->NextNodeReference;
          }
          break;
        }
        case _MessageType_t::StopGroup: {
          uint32_t GroupID = Message->Data.PauseGroup.GroupID;
          TH_lock(&this->PlayInfoListMutex);
          _PlayInfoList_NodeReference_t LastPlayInfoReference = this->GroupList[GroupID].LastReference;
          _PlayInfoList_NodeReference_t PlayInfoReference = this->GroupList[GroupID].FirstReference;
          PlayInfoReference = PlayInfoReference.Next(&this->PlayInfoList);
          TH_unlock(&this->PlayInfoListMutex); // removing locks it
          while (PlayInfoReference != LastPlayInfoReference) {
            auto PlayInfoNode = this->PlayInfoList.GetNodeByReference(PlayInfoReference);
            auto NextReference = PlayInfoNode->NextNodeReference;
            if (PlayInfoNode->data.Started) { // the others were played after this stop
              PropertiesSoundStop_t Properties;
              this->_RemoveFromPlayInfoList(PlayInfoReference, &Properties);
            }
            PlayInfoReference = NextReference;
          }
          break;
        }
        case _MessageType_t::ClosePiece: {
          // fan::throw_error("todo");
          break;
        }
      }
    }
    this->MessageQueueList.Current = 0;
    TH_unlock(&this->MessageQueueListMutex);
  }

  for (uint32_t PlayID = 0; PlayID < this->PlayList.Current;) {
    _Play_t *Play = &((_Play_t *)this->PlayList.ptr)[PlayID];
    _PlayInfoList_NodeReference_t PlayInfoReference = Play->Reference;
    auto PlayInfo = &this->PlayInfoList[PlayInfoReference];
    auto _stream = PlayInfo->_stream;
    PropertiesSoundPlay_t *Properties = &PlayInfo->properties;
    uint32_t OutputIndex = 0;
    uint32_t CanBeReadFrameCount;
    struct {
      f32_t FadePerFrame;
    }CalculatedVariables;

  gt_ReOffset:
    CanBeReadFrameCount = _stream->GetFrameAmount() - PlayInfo->offset;
    if (CanBeReadFrameCount > _constants::CallFrameCount - OutputIndex) {
      CanBeReadFrameCount = _constants::CallFrameCount - OutputIndex;
    }

    if (Properties->Flags.FadeIn || Properties->Flags.FadeOut) {
      f32_t TotalFade = Properties->FadeTo - Properties->FadeFrom;
      f32_t CurrentFadeTime = (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
      if (TotalFade < CurrentFadeTime) {
        CanBeReadFrameCount = TotalFade * _constants::opus_decode_sample_rate;
        if (CanBeReadFrameCount == 0) {
          if(Properties->Flags.FadeIn == true){
            Properties->Flags.FadeIn = false;
          }
          else if(Properties->Flags.FadeOut == true){
            PropertiesSoundStop_t PropertiesSoundStop;
            this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
            continue;
          }
        }
      }
      CalculatedVariables.FadePerFrame = (f32_t)1 / (Properties->FadeTo * _constants::opus_decode_sample_rate);
    }

    f32_t temp_out[_constants::CallFrameCount * _constants::ChannelAmount] = {0};
    _stream->buffer_end_cb(this, temp_out, CanBeReadFrameCount, PlayInfo->offset);

    if (Properties->Flags.FadeIn) {
      f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
      for (uint32_t i = 0; i < CanBeReadFrameCount; i++) {
        for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
          ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += temp_out[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
        }
        CurrentVolume += CalculatedVariables.FadePerFrame;
      }
      Properties->FadeFrom += (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
    }
    else if (Properties->Flags.FadeOut) {
      f32_t CurrentVolume = Properties->FadeFrom / Properties->FadeTo;
      CurrentVolume = (f32_t)1 - CurrentVolume;
      for (uint32_t i = 0; i < CanBeReadFrameCount; i++) {
        for (uint32_t iChannel = 0; iChannel < _constants::ChannelAmount; iChannel++) {
          ((f32_t*)Output)[(OutputIndex + i) * _constants::ChannelAmount + iChannel] += temp_out[i * _constants::ChannelAmount + iChannel] * CurrentVolume;
        }
        CurrentVolume -= CalculatedVariables.FadePerFrame;
      }
      Properties->FadeFrom += (f32_t)CanBeReadFrameCount / _constants::opus_decode_sample_rate;
    }
    else {
      for (uint32_t i = 0; i < CanBeReadFrameCount * _constants::ChannelAmount; i++) {
        ((f32_t*)Output)[OutputIndex * _constants::ChannelAmount + i] += temp_out[i];
      }
    }

    PlayInfo->offset += CanBeReadFrameCount;
    OutputIndex += CanBeReadFrameCount;

    #define JumpIfNeeded() \
      if(OutputIndex != _constants::CallFrameCount) { goto gt_ReOffset; }

    if (PlayInfo->offset == _stream->GetFrameAmount()) {
      if (Properties->Flags.Loop == true) {
        PlayInfo->offset = 0;
      }
      else {
        PropertiesSoundStop_t PropertiesSoundStop;
        this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
        continue;
      }
    }

    if (Properties->Flags.FadeIn) {
      if (Properties->FadeFrom >= Properties->FadeTo) {
        Properties->Flags.FadeIn = false;
      }
      JumpIfNeeded();
    }
    else if (Properties->Flags.FadeOut) {
      if (Properties->FadeFrom >= Properties->FadeTo) {
        PropertiesSoundStop_t PropertiesSoundStop;
        this->_RemoveFromPlayInfoList(PlayInfoReference, &PropertiesSoundStop);
        continue;
      }
      JumpIfNeeded();
    }
    else {
      JumpIfNeeded();
    }

    #undef JumpIfNeeded

    PlayID++;
  }

  {
    f32_t biggest = 0;
    for(uint32_t i = 0; i < _constants::CallFrameCount * _constants::ChannelAmount; i++){
      f32_t s = std::abs(Output[i]);
      if(s > biggest){
        biggest = s;
      }
    }
    nihl.c();
    if(biggest >= nihl.LossDivision){
      nihl.LossDivisionMax = biggest;
      nihl.LossTime = nihl.MaxLossTime;
      nihl.c();
    }
    nihl.LossTime = std::max(nihl.LossTime - _constants::DataCallbackTime, (decltype(nihl.LossTime))0);
    
    for(uint32_t i = 0; i < _constants::CallFrameCount; i++){
      nihl.CurrentDivision += (nihl.LossDivision - nihl.CurrentDivision) * 0.005f;
      for(uint32_t c = 0; c < _constants::ChannelAmount; c++){
        uint32_t idx = i * _constants::ChannelAmount + c;
        Output[idx] = std::tanh(Output[idx] / std::max(1.0f, nihl.CurrentDivision));
      }
    }
  }

  ResultFramesCB(this, Output, _constants::CallFrameCount);
}